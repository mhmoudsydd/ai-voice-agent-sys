using System.Diagnostics;

namespace Ai_Voice_Agent_Floating.Services;

public class AgentWorkflow
{
    private readonly DatabaseService _databaseService;
    private readonly AudioService _audioService;
    private readonly OllamaService _ollamaService;
    private readonly TextToSpeechService _ttsService;
    private CancellationTokenSource? _activeCts;
    private readonly object _ctsLock = new();

    public event Action<string>? StatusChanged;

    public AgentWorkflow(
        DatabaseService databaseService,
        AudioService audioService,
        OllamaService ollamaService,
        TextToSpeechService ttsService)
    {
        _databaseService = databaseService ?? throw new ArgumentNullException(nameof(databaseService));
        _audioService = audioService ?? throw new ArgumentNullException(nameof(audioService));
        _ollamaService = ollamaService ?? throw new ArgumentNullException(nameof(ollamaService));
        _ttsService = ttsService ?? throw new ArgumentNullException(nameof(ttsService));
    }

    /// <summary>
    /// Immediately interrupts any ongoing TTS speech or LLM request when the user barges in.
    /// </summary>
    public void Interrupt()
    {
        _ttsService.StopSpeaking();
        _audioService.SetAgentBusyOrSpeakingState(false);

        lock (_ctsLock)
        {
            if (_activeCts != null && !_activeCts.IsCancellationRequested)
            {
                Console.WriteLine("⚡ [Barge-In] تمت مقاطعة المساعد للاستماع لسؤالك الجديد!");
                _activeCts.Cancel();
            }
        }
    }

    public async Task<string> ProcessUserAudioAsync(string audioFilePath)
    {
        CancellationTokenSource cts;
        lock (_ctsLock)
        {
            _activeCts?.Cancel();
            _activeCts?.Dispose();
            cts = new CancellationTokenSource();
            _activeCts = cts;
        }

        var token = cts.Token;
        var totalSw = Stopwatch.StartNew();
        Console.WriteLine();
        Console.WriteLine("================================================================================");
        Console.WriteLine($"[{DateTime.Now:HH:mm:ss}] 🎙️ بدء معالجة التسجيل الصوتي...");

        try
        {
            // a) Transcribe audio
            StatusChanged?.Invoke("جاري تحويل الصوت إلى نص...");
            var stepSw = Stopwatch.StartNew();
            var userQuestion = await _audioService.TranscribeAudioAsync(audioFilePath);
            stepSw.Stop();

            token.ThrowIfCancellationRequested();

            Console.WriteLine($"[1. Whisper STT] ({stepSw.ElapsedMilliseconds} ms) الكلام المسموع منك:");
            Console.WriteLine($"    >> \"{userQuestion}\"");

            // Ignore empty or single-word noise utterances (e.g. "أه", "أي", "تشت")
            var wordCount = userQuestion.Split(' ', StringSplitOptions.RemoveEmptyEntries).Length;
            if (string.IsNullOrWhiteSpace(userQuestion) || userQuestion.Length < 4 || wordCount < 2)
            {
                Console.WriteLine("[!] صوت قصير أو غير مكتمل (أقل من كلمتين)، تم التجاهل.");
                Console.WriteLine("================================================================================");
                return string.Empty;
            }

            StatusChanged?.Invoke($"سؤالك: {userQuestion}");

            // b) Get compact relevant database schema (~8 most relevant tables for fast 0.3s SQL generation)
            var relevantSchema = await _databaseService.GetRelevantSchemaAsync(userQuestion, maxTables: 8);

            // c) Generate SQL via Ollama
            StatusChanged?.Invoke("جاري البحث في البيانات...");
            stepSw.Restart();
            var sqlQuery = await _ollamaService.GenerateSqlAsync(userQuestion, relevantSchema, token);
            stepSw.Stop();

            token.ThrowIfCancellationRequested();

            Console.WriteLine($"[2. Ollama SQL]  ({stepSw.ElapsedMilliseconds} ms) الاستعلام المرسل للداتا بيز:");
            Console.WriteLine($"    >> {sqlQuery}");

            // d) Execute SQL (with automatic self-correction retry)
            string dbResultJson;
            stepSw.Restart();
            try
            {
                dbResultJson = await _databaseService.ExecuteQueryAsync(sqlQuery);
            }
            catch (Exception sqlEx)
            {
                token.ThrowIfCancellationRequested();
                Console.WriteLine($"[!] خطأ في تنفيذ الاستعلام الأول: {sqlEx.Message.Split('\n')[0]}");
                StatusChanged?.Invoke("جاري تصحيح الاستعلام تلقائياً...");

                var correctedSql = await _ollamaService.FixSqlAsync(userQuestion, relevantSchema, sqlQuery, sqlEx.Message, token);
                Console.WriteLine($"[2b. Fixed SQL]  الاستعلام بعد التصحيح:");
                Console.WriteLine($"    >> {correctedSql}");

                dbResultJson = await _databaseService.ExecuteQueryAsync(correctedSql);
            }
            stepSw.Stop();

            token.ThrowIfCancellationRequested();

            var previewResult = dbResultJson.Length > 500
                ? dbResultJson[..500] + "... (truncated)"
                : dbResultJson;
            Console.WriteLine($"[3. DB Result]   ({stepSw.ElapsedMilliseconds} ms) النتيجة الراجعة من الداتا بيز:");
            Console.WriteLine($"    >> {previewResult}");

            // e) Humanize result via Ollama
            StatusChanged?.Invoke("جاري تجهيز الرد الصوتي...");
            stepSw.Restart();
            var arabicAnswer = await _ollamaService.HumanizeResponseAsync(userQuestion, dbResultJson, token);
            stepSw.Stop();

            token.ThrowIfCancellationRequested();

            Console.WriteLine($"[4. Ollama TTS]  ({stepSw.ElapsedMilliseconds} ms) الرد النهائي بالعربي:");
            Console.WriteLine($"    >> \"{arabicAnswer}\"");
            Console.WriteLine($"[Done] إجمالي وقت التفكير: {totalSw.Elapsed.TotalSeconds:F1} ثانية (يمكنك مقاطعة الصوت بالتحدث في أي لحظة)");
            Console.WriteLine("================================================================================");

            // f) Speak the final result (can be interrupted at any time by clicking the button!)
            StatusChanged?.Invoke($"🔊 {arabicAnswer} (اضغط للمقاطعة)");
            _audioService.SetAgentBusyOrSpeakingState(true);
            try
            {
                await _ttsService.SpeakAsync(arabicAnswer, token);
            }
            finally
            {
                _audioService.SetAgentBusyOrSpeakingState(false);
            }

            return arabicAnswer;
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

            const string errorMessage = "عذراً، حدث خطأ أثناء معالجة طلبك.";
            StatusChanged?.Invoke($"⚠️ {errorMessage}");
            try
            {
                await _ttsService.SpeakAsync(errorMessage, token);
            }
            catch
            {
                // Ignore secondary TTS failures
            }

            throw new InvalidOperationException($"Workflow execution failed: {ex.Message}", ex);
        }
    }
}
