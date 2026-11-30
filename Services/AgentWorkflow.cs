using System.Diagnostics;
using System.Text.RegularExpressions;

namespace Ai_Voice_Agent_Floating.Services;

public class AgentWorkflow
{
    private readonly DatabaseService _databaseService;
    private readonly AudioService _audioService;
    private readonly OllamaService _ollamaService;
    private readonly OllamaService _sqlOllamaService;
    private readonly TextToSpeechService _ttsService;
    private readonly ConversationMemory _memory;
    private CancellationTokenSource? _activeCts;
    private readonly object _ctsLock = new();

    // Single-word follow-ups that are valid only when there is a previous question (e.g. "أساميهم؟", "عددهم؟")
    private static readonly Regex SingleWordFollowUpPattern = new(
        @"(?:اسم|إسم|أسام|اسام|أسماء|اسماء|عدد|كام|فين|مين)",
        RegexOptions.Compiled);

    public event Action<string>? StatusChanged;

    /// <summary>
    /// Notes + learned questions of the CURRENT database (replaced when the database changes). Null = disabled.
    /// </summary>
    public KnowledgeStore? Knowledge { get; set; }

    /// <summary>Learn from successful LLM answers (stand-alone questions only).</summary>
    public bool LearnFromAnswers { get; set; } = true;

    private string? _lastLearnedQuestion;

    /// <summary>
    /// The user said the last answer was wrong: forget its learned SQL so it is never reused.
    /// </summary>
    public bool ForgetLastLearnedAnswer()
    {
        var removed = Knowledge?.Forget(_lastLearnedQuestion) ?? false;
        _lastLearnedQuestion = null;
        return removed;
    }

    public AgentWorkflow(
        DatabaseService databaseService,
        AudioService audioService,
        OllamaService ollamaService,
        TextToSpeechService ttsService,
        ConversationMemory? memory = null,
        OllamaService? sqlOllamaService = null)
    {
        _databaseService = databaseService ?? throw new ArgumentNullException(nameof(databaseService));
        _audioService = audioService ?? throw new ArgumentNullException(nameof(audioService));
        _ollamaService = ollamaService ?? throw new ArgumentNullException(nameof(ollamaService));
        _sqlOllamaService = sqlOllamaService ?? ollamaService;
        _ttsService = ttsService ?? throw new ArgumentNullException(nameof(ttsService));
        _memory = memory ?? new ConversationMemory();
    }

    /// <summary>
    /// Forgets all previous questions so the next question starts a brand-new topic.
    /// </summary>
    public void StartNewConversation()
    {
        _memory.Clear();
        _databaseService.ResetConversationContext();
        Console.WriteLine("🧹 [Context] تم بدء محادثة جديدة.");
    }

    // ===== Questions asked while the agent is still answering are queued, not lost =====
    // One question is understood at a time (keeps follow-ups in order) and one answer is spoken at a time,
    // but the NEXT question is already being understood while the current answer is being spoken.
    private readonly SemaphoreSlim _thinkLock = new(1, 1);
    private readonly SemaphoreSlim _speakLock = new(1, 1);
    private int _turnsInFlight;
    private int _connectorIndex;
    private DateTime _lastClarificationUtc = DateTime.MinValue;

    // Matches the agent's own error / clarification / thinking filler phrases if picked up by the microphone from speakers
    private static readonly Regex AgentOwnEchoPhrasesPattern = new(
        @"(?:حصلت\s+مشكل[هة]|بدور[هة]?\s+عل[ىي]\s+[إا]جاب[هة]|تسأل(?:ه|ها)\s+تاني\s+بطريق[هة]|مسمعتش\s+الكلم[هة]\s+كويس|مفهمتش\s+قصدك\s+كويس|تقصد\s+[إا]يه\s+بالظبط\s+من\s+الل[يى]\s+ف[يى]\s+السيستم|ثوان[يى]\s+(?:هشوف|هدورلك)\s+(?:عند[يى]\s+)?ف[يى]\s+السيستم|لحظ[هة]\s+واحد[هة]\s+[أا]بصلك\s+ف[يى]\s+البيانات)",
        RegexOptions.Compiled | RegexOptions.IgnoreCase);

    // Said before answering a question that was asked while the agent was busy — so it sounds like a person
    private static readonly string[] QueuedQuestionConnectors =
    [
        "تمام، ونيجي بقى لسؤالك التاني. ",
        "طيب، وبالنسبة للي سألت عليه دلوقتي، ",
        "وعشان أرد على سؤالك الجديد، ",
        "وبخصوص سؤالك التاني، ",
        "ماشي، ونرجع لسؤالك. ",
    ];

    private CancellationToken SessionToken
    {
        get
        {
            lock (_ctsLock)
            {
                _activeCts ??= new CancellationTokenSource();
                return _activeCts.Token;
            }
        }
    }

    /// <summary>
    /// Stops everything (current answer AND queued questions) — the user clicked the button to interrupt.
    /// </summary>
    public void Interrupt()
    {
        _ttsService.StopSpeaking();
        _audioService.SetAgentBusyOrSpeakingState(false);

        lock (_ctsLock)
        {
            if (_activeCts != null && !_activeCts.IsCancellationRequested && Volatile.Read(ref _turnsInFlight) > 0)
                Console.WriteLine("⚡ [Barge-In] تمت مقاطعة المساعد — اسأل سؤالك الجديد!");
            _activeCts?.Cancel();
            _activeCts?.Dispose();
            _activeCts = new CancellationTokenSource();
        }
    }

    public async Task<string> ProcessUserAudioAsync(string audioFilePath, bool heardWhileAgentSpoke = false)
    {
        var token = SessionToken;
        bool askedWhileBusy = Interlocked.Increment(ref _turnsInFlight) > 1;
        var totalSw = Stopwatch.StartNew();

        try
        {
            // a) Transcribe audio
            if (!askedWhileBusy)
                StatusChanged?.Invoke("جاري تحويل الصوت إلى نص...");
            var stepSw = Stopwatch.StartNew();
            var userQuestion = await _audioService.TranscribeAudioAsync(audioFilePath);
            stepSw.Stop();

            token.ThrowIfCancellationRequested();

            // The microphone also hears the agent's own voice from the speakers: cut that part out,
            // e.g. "مستودع الشيخ زايد 3906 جنيه ... كنت عايز أعرف كام مكينة" -> "كنت عايز أعرف كام مكينة"
            if (!string.IsNullOrWhiteSpace(userQuestion) && AgentOwnEchoPhrasesPattern.IsMatch(userQuestion))
            {
                Console.WriteLine($"[Echo] اتجاهل — ده صدى صوت المساعد نفسه من السماعات: \"{userQuestion}\"");
                return string.Empty;
            }

            if (heardWhileAgentSpoke || (DateTime.UtcNow - _ttsService.LastSpokenAtUtc < TimeSpan.FromSeconds(3.5)))
            {
                var userPart = RemoveAgentEcho(userQuestion);
                if (userPart == null)
                {
                    Console.WriteLine($"[Echo] اتجاهل — ده صوتي أنا من السماعات: \"{userQuestion}\"");
                    return string.Empty;
                }

                if (!string.Equals(userPart, userQuestion, StringComparison.Ordinal))
                {
                    Console.WriteLine($"[Echo] شلت صوتي من التسجيل: \"{userQuestion}\" -> \"{userPart}\"");
                    userQuestion = userPart;
                }
            }

            string? answer;
            await _thinkLock.WaitAsync(token);
            try
            {
                Console.WriteLine();
                Console.WriteLine("================================================================================");
                Console.WriteLine($"[{DateTime.Now:HH:mm:ss}] 🎙️ بدء معالجة التسجيل الصوتي...{(askedWhileBusy ? " (سؤال اتسأل وأنا مشغول — هرد عليه بعد اللي قبله)" : "")}");
                Console.WriteLine($"[1. Whisper STT] ({stepSw.ElapsedMilliseconds} ms) الكلام المسموع منك:");
                Console.WriteLine($"    >> \"{userQuestion}\"");

                if (askedWhileBusy)
                    StatusChanged?.Invoke($"📝 سمعت سؤالك: «{userQuestion}» — هرد عليه أول ما أخلص");

                answer = await UnderstandAndAnswerAsync(userQuestion, totalSw, askedWhileBusy, token);
            }
            finally
            {
                _thinkLock.Release();
            }

            if (answer == null)
                return string.Empty;

            // f) Speak — after any answer that is still playing
            await _speakLock.WaitAsync(token);
            try
            {
                var spoken = askedWhileBusy ? NextConnector() + answer : answer;
                StatusChanged?.Invoke($"🔊 {spoken} (اضغط للمقاطعة)");
                _audioService.SetAgentBusyOrSpeakingState(true);
                try
                {
                    await _ttsService.SpeakAsync(spoken, token);
                }
                finally
                {
                    _audioService.SetAgentBusyOrSpeakingState(false);
                }
            }
            finally
            {
                _speakLock.Release();
            }

            return answer;
        }
        catch (OperationCanceledException)
        {
            _audioService.SetAgentBusyOrSpeakingState(false);
            return string.Empty;
        }
        catch (Exception ex)
        {
            _audioService.SetAgentBusyOrSpeakingState(false);
            Console.WriteLine($"[❌ ERROR] فشل التنفيذ: {ex.Message}");
            Console.WriteLine("================================================================================");

            const string errorMessage = "معلش، مسمعتش السؤال بوضوح أو حصلت مشكلة. ممكن تسأله تاني؟";
            StatusChanged?.Invoke($"⚠️ {errorMessage}");

            // Only ask the user to repeat ONCE within a short window; never nag repeatedly in a loop
            if (DateTime.UtcNow - _lastClarificationUtc > TimeSpan.FromSeconds(10))
            {
                _lastClarificationUtc = DateTime.UtcNow;
                try
                {
                    await _speakLock.WaitAsync(token);
                    try
                    {
                        _audioService.SetAgentBusyOrSpeakingState(true);
                        try
                        {
                            await _ttsService.SpeakAsync(errorMessage, token);
                        }
                        finally
                        {
                            _audioService.SetAgentBusyOrSpeakingState(false);
                        }
                    }
                    finally
                    {
                        _speakLock.Release();
                    }
                }
                catch
                {
                    // Ignore secondary TTS failures
                }
            }
            else
            {
                Console.WriteLine("[Clarification] تم طلب إعادة السؤال منذ لحظات — مش هكرر الطلب تاني عشان مزهقش المستخدم.");
            }

            throw new InvalidOperationException($"Workflow execution failed: {ex.Message}", ex);
        }
        finally
        {
            Interlocked.Decrement(ref _turnsInFlight);
        }
    }

    private string NextConnector() =>
        QueuedQuestionConnectors[Interlocked.Increment(ref _connectorIndex) % QueuedQuestionConnectors.Length];

    private static string NormalizeWord(string word) =>
        Regex.Replace(word.Replace('ة', 'ه').Replace('ى', 'ي').Replace('أ', 'ا').Replace('إ', 'ا').Replace('آ', 'ا'), @"[^\p{L}\p{N}]", "");

    /// <summary>
    /// Removes the agent's own words (picked up from the speakers) from the start / end of what the microphone heard.
    /// Returns null when nothing of the user's is left (pure echo).
    /// </summary>
    private string? RemoveAgentEcho(string heard)
    {
        var words = heard.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (words.Length == 0)
            return null;

        if (DateTime.UtcNow - _ttsService.LastSpokenAtUtc > TimeSpan.FromSeconds(90))
            return heard;

        var agentText = _ttsService.LastSpokenText;
        var agentWords = agentText.Split(' ', StringSplitOptions.RemoveEmptyEntries)
            .Select(NormalizeWord).Where(w => w.Length > 1).ToHashSet();
        bool agentSaidNumbers = Regex.IsMatch(agentText, @"\d");

        // Numbers are often heard differently ("3906" -> "3,096"), so any number counts as the agent's when it said numbers
        bool IsAgentWord(string word)
        {
            var w = NormalizeWord(word);
            if (w.Length == 0) return true;                       // punctuation only
            if (w.All(char.IsDigit)) return agentSaidNumbers;
            if (w.Length > 3 && (w[0] == 'و' || w[0] == 'ف') && agentWords.Contains(w[1..])) return true;
            return agentWords.Contains(w);
        }

        var isAgent = words.Select(IsAgentWord).ToArray();

        // Best cut points: the longest prefix / suffix that is clearly the agent's speech
        // (>= 3 more agent words than user words AND >= 75% agent words), so a user's own
        // "مستودع العاصمة فيه كام درج؟" keeps its "مستودع العاصمة"
        int BestCut(IEnumerable<int> order)
        {
            int score = 0, best = 0, cut = 0, n = 0, agent = 0;
            foreach (var i in order)
            {
                n++;
                if (isAgent[i]) agent++;
                score += isAgent[i] ? 1 : -1;
                if (score > best && score >= 3 && agent >= 0.75 * n) { best = score; cut = n; }
            }
            return cut;
        }

        int prefix = BestCut(Enumerable.Range(0, words.Length));
        int suffix = BestCut(Enumerable.Range(prefix, words.Length - prefix).Reverse());
        var kept = words.Skip(prefix).Take(words.Length - prefix - suffix).ToArray();

        // What is left must be mostly the user's own words, and at least 2 of them
        int userWords = kept.Count(w => !IsAgentWord(w));
        if (kept.Length < 2 || userWords < 1 || userWords < kept.Length * 0.34)
            return null;

        return string.Join(' ', kept).Trim(' ', '،', ',', '.');
    }

    /// <summary>
    /// Everything between "what did the user say" and "what do I answer": context, SQL, database, Egyptian answer.
    /// Returns null when the utterance is ignored (noise / too short).
    /// </summary>
    private async Task<string?> UnderstandAndAnswerAsync(string userQuestion, Stopwatch totalSw, bool askedWhileBusy, CancellationToken token)
    {
        var stepSw = new Stopwatch();
        {
            // Everyday talk ("السلام عليكم", "عامل إيه؟", "شكرا") -> instant human reply, no database
            var quickReply = SmallTalk.TryReply(userQuestion, out var greetingPrefix);
            if (quickReply != null)
            {
                Console.WriteLine($"[Chat] رد سريع:");
                Console.WriteLine($"    >> \"{quickReply}\"");
                Console.WriteLine("================================================================================");
                return quickReply;
            }

            // Forget stale context from an old conversation (idle timeout)
            if (_memory.ExpireIfIdle())
            {
                _databaseService.ResetConversationContext();
                Console.WriteLine("[Context] مر وقت طويل من آخر سؤال — بدء محادثة جديدة.");
            }

            var history = _memory.GetTurns();

            // Ignore empty or single-word noise utterances (e.g. "أه", "أي", "تشت"),
            // but accept single-word follow-ups like "أساميهم؟" when there is a previous question.
            var wordCount = userQuestion.Split(' ', StringSplitOptions.RemoveEmptyEntries).Length;
            bool isValidSingleWordFollowUp = history.Count > 0 && wordCount == 1 && SingleWordFollowUpPattern.IsMatch(userQuestion);
            if (string.IsNullOrWhiteSpace(userQuestion) || userQuestion.Length < 4 || (wordCount < 2 && !isValidSingleWordFollowUp))
            {
                Console.WriteLine("[!] صوت قصير أو غير مكتمل (أقل من كلمتين)، تم التجاهل.");
                Console.WriteLine("================================================================================");
                return null;
            }

            // General overview question about the connected database ("إيه اللي في المشروع؟", "السيستم فيه إيه؟")
            var overviewReply = await _databaseService.TryAnswerSchemaOverviewAsync(userQuestion);
            if (overviewReply != null)
            {
                Console.WriteLine($"[Schema Overview] ملخص محتوى السيستم:");
                Console.WriteLine($"    >> \"{overviewReply}\"");
                Console.WriteLine("================================================================================");
                return overviewReply;
            }

            // Not about a matched table/entity ("قولي نكتة", "الجو عامل إيه؟", or a misheard word like "إيه الكامات اللي في المشروع؟"):
            // answer directly in clean Egyptian Arabic (or politely ask to repeat ONCE if it sounded like an unclear system question).
            if (!_databaseService.LooksLikeDataQuestion(userQuestion) &&
                !(history.Count > 0 && _databaseService.HasFollowUpMarker(userQuestion)))
            {
                stepSw.Restart();
                var topicReply = SmallTalk.TryTopicReply(userQuestion);
                if (topicReply != null)
                {
                    stepSw.Stop();
                    Console.WriteLine($"[Chat] ({stepSw.ElapsedMilliseconds} ms) رد محادثة:");
                    Console.WriteLine($"    >> \"{topicReply}\"");
                    Console.WriteLine("================================================================================");
                    return topicReply;
                }

                // Unclear/unmatched utterance: ask the user to repeat at most ONCE within 12 seconds
                if (DateTime.UtcNow - _lastClarificationUtc < TimeSpan.FromSeconds(12))
                {
                    stepSw.Stop();
                    Console.WriteLine("[Clarification] كلام غير واضح بعد طلب الإعادة — تم التجاهل بهدوء بدون تكرار الطلب.");
                    Console.WriteLine("================================================================================");
                    if (!askedWhileBusy)
                        StatusChanged?.Invoke("🎤 في انتظار سؤالك...");
                    return null;
                }

                _lastClarificationUtc = DateTime.UtcNow;
                var clarificationReply = SmallTalk.FallbackConversationalReply(userQuestion);
                stepSw.Stop();
                Console.WriteLine($"[Chat] ({stepSw.ElapsedMilliseconds} ms) طلب استيضاح (مرة واحدة):");
                Console.WriteLine($"    >> \"{clarificationReply}\"");
                Console.WriteLine("================================================================================");
                return clarificationReply;
            }

            if (history.Count > 0)
            {
                if (_databaseService.LooksLikeFollowUp(userQuestion))
                {
                    Console.WriteLine($"[Context] سؤال متابعة — آخر سؤال: \"{history[^1].Question}\"");
                }
                else
                {
                    // A complete new question: answer it on its own so the previous topic can't leak into its SQL
                    Console.WriteLine("[Context] سؤال جديد مستقل — مش هربطه بالأسئلة اللي قبله.");
                    history = [];
                    _databaseService.ResetConversationContext();
                }
            }

            // While another answer is playing its text stays on screen; this question's progress is only logged
            void Status(string text)
            {
                if (!askedWhileBusy) StatusChanged?.Invoke(text);
            }

            Status($"سؤالك: {userQuestion}");

            // b) Resolve SQL instantly via the Database's Relational Foreign-Key/Bridge Graph (1 ms, 100% accurate),
            //    falling back to Ollama LLM (with conversation history) for custom analytical or follow-up queries!
            Status("جاري البحث في البيانات...");
            stepSw.Restart();
            string? relevantSchema = null;
            var sqlQuery = await _databaseService.TryResolveSqlFromRelationalGraphAsync(userQuestion, hasConversationHistory: history.Count > 0);
            bool resolvedByGraph = !string.IsNullOrWhiteSpace(sqlQuery);
            bool resolvedFromLearned = false;
            if (!resolvedByGraph)
            {
                // The LLM now owns the conversation context (it sees the previous SQL), so drop the graph's own follow-up state
                _databaseService.ResetConversationContext();

                // Same stand-alone question already answered correctly on this database -> reuse its SQL instantly
                if (history.Count == 0 && LearnFromAnswers)
                {
                    sqlQuery = Knowledge?.FindExactSql(userQuestion);
                    resolvedFromLearned = !string.IsNullOrWhiteSpace(sqlQuery);
                }

                if (!resolvedFromLearned)
                {
                    // Speak a quick pre-cached thinking phrase ("ثواني هشوف عندي في السيستم وأرجعلك") IN PARALLEL
                    // while Ollama translates the query so the user gets instant feedback with zero added delay!
                    if (!askedWhileBusy)
                    {
                        _ = Task.Run(async () =>
                        {
                            if (!await _speakLock.WaitAsync(0, token))
                                return;
                            try
                            {
                                _audioService.SetAgentBusyOrSpeakingState(true);
                                try
                                {
                                    await _ttsService.SpeakThinkingFillerAsync(token);
                                }
                                finally
                                {
                                    _audioService.SetAgentBusyOrSpeakingState(false);
                                }
                            }
                            catch
                            {
                            }
                            finally
                            {
                                _speakLock.Release();
                            }
                        }, token);
                    }

                    // For follow-ups like "اسمهم إيه؟" the current question names no table, so include the previous question when picking schema
                    var schemaSearchText = history.Count > 0 ? $"{userQuestion} {history[^1].Question}" : userQuestion;
                    relevantSchema = await _databaseService.GetRelevantSchemaAsync(schemaSearchText, maxTables: 8);
                    var knowledgeBlock = Knowledge?.BuildPromptBlock(schemaSearchText, maxExamples: LearnFromAnswers ? 2 : 0);

                    // Questions linking two things several keys apart: the code writes FROM/JOIN/WHERE,
                    // the LLM only writes the SELECT part (stand-alone questions; follow-ups keep the LLM's own SQL)
                    var skeleton = history.Count == 0 ? _databaseService.BuildJoinSkeleton(userQuestion) : null;
                    sqlQuery = await _sqlOllamaService.GenerateSqlAsync(
                        userQuestion, relevantSchema, history, token, knowledgeBlock, skeleton?.PromptText, skeleton?.StopAtFrom ?? false);
                    if (skeleton != null)
                    {
                        var merged = _databaseService.ApplyJoinSkeleton(sqlQuery, skeleton);
                        if (!string.Equals(merged, sqlQuery, StringComparison.Ordinal))
                            Console.WriteLine($"[Join Skeleton] الموديل كتب: {sqlQuery}");
                        sqlQuery = merged;
                    }
                    else if (history.Count > 0)
                    {
                        sqlQuery = _databaseService.EnsureFollowUpPreservesWhereFilter(sqlQuery, history[^1].Sql, userQuestion);
                    }

                    sqlQuery = _databaseService.EnsureCompletionStatusFilterMatchesIntent(sqlQuery, userQuestion);
                }
            }
            stepSw.Stop();

            token.ThrowIfCancellationRequested();

            var engineName = resolvedByGraph ? "Relational Graph" : resolvedFromLearned ? "Learned Answer" : "Ollama LLM";
            Console.WriteLine($"[2. SQL Engine]  ({stepSw.ElapsedMilliseconds} ms, {engineName}) الاستعلام المرسل للداتا بيز:");
            Console.WriteLine($"    >> {sqlQuery}");

            // d) Execute SQL (with automatic self-correction retry)
            string dbResultJson;
            string executedSql = sqlQuery!;
            stepSw.Restart();
            try
            {
                var intentMismatch = _databaseService.GetQueryIntentMismatch(sqlQuery!, userQuestion);
                if (intentMismatch != null)
                    throw new InvalidOperationException(intentMismatch);

                dbResultJson = await _databaseService.ExecuteQueryAsync(sqlQuery!);
            }
            catch (Exception sqlEx)
            {
                token.ThrowIfCancellationRequested();
                Console.WriteLine($"[!] خطأ في تنفيذ الاستعلام الأول: {sqlEx.Message.Split('\n')[0]}");
                Status("جاري تصحيح الاستعلام تلقائياً...");

                var schemaSearchText = history.Count > 0 ? $"{userQuestion} {history[^1].Question}" : userQuestion;
                relevantSchema ??= await _databaseService.GetRelevantSchemaAsync(schemaSearchText, maxTables: 8);
                var correctedSql = await _sqlOllamaService.FixSqlAsync(userQuestion, relevantSchema, sqlQuery!, sqlEx.Message, history, token);
                Console.WriteLine($"[2b. Fixed SQL]  الاستعلام بعد التصحيح:");
                Console.WriteLine($"    >> {correctedSql}");

                var correctedIntentMismatch = _databaseService.GetQueryIntentMismatch(correctedSql, userQuestion);
                if (correctedIntentMismatch != null)
                    throw new InvalidOperationException($"تعذر إنشاء استعلام يطابق نوع السؤال (مبلغ/عدد): {correctedIntentMismatch}", sqlEx);

                dbResultJson = await _databaseService.ExecuteQueryAsync(correctedSql);
                executedSql = correctedSql;
            }
            stepSw.Stop();

            token.ThrowIfCancellationRequested();

            var previewResult = dbResultJson.Length > 500
                ? dbResultJson[..500] + "... (truncated)"
                : dbResultJson;
            Console.WriteLine($"[3. DB Result]   ({stepSw.ElapsedMilliseconds} ms) النتيجة الراجعة من الداتا بيز:");
            Console.WriteLine($"    >> {previewResult}");

            // e) Humanize result via Ollama (Egyptian colloquial)
            Status("جاري تجهيز الرد الصوتي...");
            stepSw.Restart();
            var arabicAnswer = await _ollamaService.HumanizeResponseAsync(userQuestion, dbResultJson, token);
            stepSw.Stop();

            token.ThrowIfCancellationRequested();

            // Remember this turn so the next question can refer to it ("اسمهم إيه؟", "طب وفي ...؟")
            _memory.Add(userQuestion, executedSql, arabicAnswer);

            // Learn: a stand-alone question the LLM answered with a working, non-empty result becomes an example
            // for this database (wrong ones can be removed with "آخر إجابة غلط" in the menu)
            if (!resolvedByGraph && !resolvedFromLearned && LearnFromAnswers && history.Count == 0 &&
                Knowledge != null && !IsEmptyResult(dbResultJson))
            {
                Knowledge.Remember(userQuestion, executedSql);
                _lastLearnedQuestion = userQuestion;
                Console.WriteLine($"[Knowledge] 🧠 اتعلمت السؤال ده ({Knowledge.ExampleCount} سؤال متعلم للداتا بيز دي).");
            }
            else if (resolvedFromLearned)
            {
                _lastLearnedQuestion = userQuestion;
            }

            Console.WriteLine($"[4. Ollama TTS]  ({stepSw.ElapsedMilliseconds} ms) الرد النهائي بالعربي:");
            Console.WriteLine($"    >> \"{arabicAnswer}\"");
            Console.WriteLine($"[Done] إجمالي وقت التفكير: {totalSw.Elapsed.TotalSeconds:F1} ثانية (تقدر تسألني السؤال اللي بعده وأنا بتكلم)");
            Console.WriteLine("================================================================================");

            // "صباح الخير، عندنا كام منتج؟" -> "صباح النور! عندك 45 منتج في السيستم."
            return greetingPrefix + arabicAnswer;
        }
    }

    // "[]", or one row whose every value is null / 0 ("SUM" over nothing) — not worth learning
    private static bool IsEmptyResult(string json)
    {
        var compact = Regex.Replace(json ?? string.Empty, @"\s+", "");
        return compact.Length == 0 || compact == "[]" ||
               Regex.IsMatch(compact, @"^\[\{(""[^""]*"":(null|0(\.0+)?),?)+\}\]$");
    }
}
