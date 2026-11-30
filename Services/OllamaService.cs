using System.IO;
using System.Net.Http;
using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;

namespace Ai_Voice_Agent_Floating.Services;

public class OllamaService
{
    private readonly HttpClient _httpClient;
    private readonly string _modelName;

    public OllamaService(HttpClient? httpClient = null, string modelName = "qwen2.5:3b")
    {
        _httpClient = httpClient ?? new HttpClient();
        if (_httpClient.BaseAddress == null)
        {
            _httpClient.BaseAddress = new Uri("http://localhost:11434");
        }

        _modelName = modelName;
    }

    // IMPORTANT: keep the SAME num_ctx for every request — changing it between requests forces Ollama to reload the model.
    // 3072 leaves room for rules + examples + schema + conversation history without silently truncating the prompt start.
    private const int ContextWindowTokens = 3072;

    public async Task<string> GenerateSqlAsync(
        string userQuestion,
        string schema,
        IReadOnlyList<ConversationTurn>? history = null,
        CancellationToken cancellationToken = default,
        string? databaseKnowledge = null,
        string? readyJoins = null,
        bool stopAtFrom = false)
    {
        if (string.IsNullOrWhiteSpace(userQuestion))
            throw new ArgumentException("User question cannot be empty.", nameof(userQuestion));

        if (string.IsNullOrWhiteSpace(schema))
            throw new ArgumentException("Database schema cannot be empty.", nameof(schema));

        var prompt = BuildSqlPrompt(userQuestion, schema, history, databaseKnowledge, readyJoins);

        try
        {
            // With ready joins the model only has to write "SELECT ...": stop reading at FROM (the code writes the rest)
            var rawResponse = await SendGenerateRequestAsync(prompt, SqlSystemPrompt, maxTokens: 120, cancellationToken: cancellationToken, stopAtFrom: stopAtFrom);
            return CleanSqlOutput(rawResponse);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Failed to generate SQL from Ollama: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// The exact text-to-SQL prompt sent to the model (with <see cref="SqlSystemPrompt"/> as the system message).
    /// Public so LlmTraining/SchemaDump builds fine-tuning data with the very same prompt.
    /// </summary>
    public static string BuildSqlPrompt(
        string userQuestion,
        string schema,
        IReadOnlyList<ConversationTurn>? history = null,
        string? databaseKnowledge = null,
        string? readyJoins = null)
    {
        var sanitizedQuestion = SanitizeQuestionForSql(userQuestion);

        // Static prefix first, variable parts (schema, notes, history, question) last:
        // Ollama keeps the already-read prefix in its cache, so only the variable tail is re-read per question.
        var knowledgeBlock = string.IsNullOrWhiteSpace(databaseKnowledge) ? string.Empty : databaseKnowledge.Trim() + "\n";
        if (!string.IsNullOrWhiteSpace(readyJoins))
            knowledgeBlock += readyJoins.Trim() + "\n";
        return $"""
            {SqlPromptStaticPrefix}
            {schema}
            {knowledgeBlock}{BuildHistoryBlock(history)}
            Question: {sanitizedQuestion}
            T-SQL Query:
            """;
    }

    private static readonly Regex FromKeywordPattern = new(@"\sFROM\s", RegexOptions.IgnoreCase | RegexOptions.Compiled);

    private const string ChatSystemPrompt =
        "إنت مساعد صوتي مصري ودود وخفيف الدم. بترد بالعامية المصرية بس (مش فصحى)، في جملة أو اتنين قصيرين، " +
        "من غير إيموجي ولا رموز ولا نقط. ممنوع تألف أي أرقام أو معلومات عن شغل المستخدم أو بياناته: " +
        "لو سأل عنها قوله يسألك عنها وإنت هتجيبها له من الداتا بيز. " +
        "إنت مش متوصل بالنت: لو سأل عن الجو أو الأخبار أو الساعة أو أي حاجة لحظية، قول بصراحة وبلطف إنك مش عارفها.";

    /// <summary>
    /// Everyday conversation that is not about the database ("قولي نكتة", "إيه رأيك في ..."): a short, friendly
    /// Egyptian reply. Data questions never come here.
    /// </summary>
    public async Task<string> ChatAsync(string userMessage, IReadOnlyList<ConversationTurn>? history = null, CancellationToken cancellationToken = default)
    {
        var context = history is { Count: > 0 }
            ? string.Join("\n", history.TakeLast(2).Select(t => $"المستخدم: {t.Question}\nإنت: {t.Answer}")) + "\n"
            : string.Empty;

        // Small models copy examples far better than they follow rules: a few natural Egyptian replies first
        var prompt = $"""
            المستخدم: أنا تعبان النهارده من الشغل
            إنت: ألف سلامة عليك، خد لك بريك صغير واشرب حاجة سخنة، وأنا هنا لو احتجت أي حاجة.
            المستخدم: قولي نكتة
            إنت: مرة واحد بخيل اتصل بالدليفري وقاله ابعتلي المنيو بس، الأكل مش لازم.
            المستخدم: الجو عامل إيه برة؟
            إنت: والله معرفش، أنا مش متوصل بالنت، بس لو الدنيا حر خلي بالك واشرب ميه كتير.
            المستخدم: إيه رأيك في الأهلي؟
            إنت: أنا محايد في الكورة، بس الماتشات الحلوة بتفرّح الكل.
            {context}المستخدم: {userMessage}
            إنت:
            """;
        var reply = await SendGenerateRequestAsync(prompt, ChatSystemPrompt, maxTokens: 90, cancellationToken: cancellationToken);

        // One clean paragraph, no emoji / markdown / role labels / stray foreign letters ("مñanaً")
        reply = Regex.Replace(reply, @"^\s*(?:إنت|انت|المساعد)\s*:\s*", "");
        reply = Regex.Replace(reply, @"(?:\r?\n)+(?:المستخدم|User)\s*:.*$", "", RegexOptions.Singleline);
        reply = Regex.Replace(reply, @"[\p{So}\p{Cs}*#_`""]", "");
        reply = Regex.Replace(reply, @"[^\p{IsArabic}\p{IsBasicLatin}\s،؟]", "");
        reply = Regex.Replace(reply, @"\s+", " ").Trim();
        return string.IsNullOrWhiteSpace(reply) ? "معلش مفهمتش قصدك، ممكن تقولها تاني؟" : reply;
    }

    /// <summary>
    /// Loads the model and makes Ollama read the fixed SQL rules + examples once at startup.
    /// Later questions reuse that cached prefix, so the first real question doesn't pay for it
    /// (~800 tokens ≈ 25+ seconds on a CPU-only device).
    /// </summary>
    public async Task WarmUpAsync(CancellationToken cancellationToken = default)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        await SendGenerateRequestAsync(SqlPromptStaticPrefix, SqlSystemPrompt, maxTokens: 1, cancellationToken: cancellationToken);
        Console.WriteLine($"[Ollama] ✅ Model '{_modelName}' loaded and SQL rules cached ({sw.ElapsedMilliseconds} ms).");
    }

    public const string SqlSystemPrompt =
        "You are an expert Microsoft SQL Server (T-SQL) generator. Return ONLY raw executable T-SQL without markdown or explanations.";

    // Must stay byte-identical between requests (no interpolation), otherwise Ollama's prompt cache is lost.
    private const string SqlPromptStaticPrefix = """
            Convert the Egyptian-Arabic question into ONE simple Microsoft SQL Server (T-SQL) SELECT query, using ONLY tables and columns that appear in the schema below.

            Rules:
            1. Output ONLY the SQL on a single line. No markdown, no comments, no explanation.
            2. Use the exact two-part [Schema].[Table] names from the schema. Write columns as [Column] or alias.[Column] — NEVER put a column name inside quotes (N'Name' is WRONG, [Name] is right).
            3. Choose the operation from the wording:
               - "سعر X / X بكام / سعره كام / تمن X" -> SELECT the price column of record X (NOT COUNT)
               - "كام / عدد" + a thing (كام منتج، عدد الموردين) -> COUNT(*)
               - "إجمالي / مجموع / بكام" + money, sales, purchases, amounts -> SUM([the amount/total column]) — NOT COUNT
               - "متوسط" -> AVG([column])
               - "أغلى / أكبر / أعلى / أكتر" -> SELECT TOP 1 ... ORDER BY ... DESC ; "أرخص / أقل" -> ORDER BY ... ASC
               - "في كل / لكل / حسب" -> GROUP BY, and return the group's name column together with the value
               - "أسماء / أسامي / اسمهم / إيه هي" -> select the name column ([Name], [FullName], [Title] ...); if the table has NO name column (e.g. Sales, Invoices, Orders), select its amount and date columns ([TotalAmount], [TransactionDate])
               - Date/time filters: "النهارده / اليوم" -> >= CAST(GETDATE() AS date) ; "آخر أسبوع / هذا الأسبوع / الأسبوع ده / خلال الأسبوع" -> >= DATEADD(DAY, -7, GETDATE()) ; "الشهر ده / هذا الشهر / آخر شهر" -> >= DATEADD(DAY, -30, GETDATE()) ; "السنة دي" -> >= DATEADD(YEAR, -1, GETDATE()). NEVER invent hardcoded past years like '2023-...'.
               - Completed vs failed transactions: "التي تمت / اللي تمت / الناجحة / المدفوعة" -> WHERE [FailedAt] IS NULL ; "التي فشلت / اللي فشلت / الفاشلة" -> WHERE [FailedAt] IS NOT NULL.
            4. Do NOT add WHERE filters (Status, IsActive, Type ...) unless the question explicitly asks for them.
            5. Read a value from the table it describes (a product's price is in the products table). JOIN only when the needed columns are in different tables, using the FK shown as FK->. If the schema shows a "JOIN PATH" between the tables you need, copy those exact JOINs (you may skip the last table when you only filter by its Id).
            6. Respect data types in parentheses (int, num, date, bit). A column with no type is text. Never compare an (int) or (bit) column to text.
            7. If the schema shows "DB VALUE MATCH: ... (best query for related records: FROM X WHERE [FkCol] = Id)" and the question filters by that specific value, use that exact filter. Prefix Arabic text literals with N (N'...').
            8. SQL Server syntax only: TOP n, never LIMIT.

            Examples (from a DIFFERENT database — only to show the style, never copy these table names):
            Q: عندنا كام عميل؟ -> SELECT COUNT(*) AS TotalCount FROM [Sales].[Customers]
            Q: إجمالي الفواتير كام؟ -> SELECT SUM([TotalAmount]) AS Total FROM [Sales].[Invoices]
            Q: إجمالي المبيعات خلال هذا الأسبوع كام؟ -> SELECT SUM([TotalAmount]) AS Total FROM [Sales].[Invoices] WHERE [InvoiceDate] >= DATEADD(DAY, -7, GETDATE())
            Q: متوسط سعر الأصناف كام؟ -> SELECT AVG([Price]) AS AveragePrice FROM [Inventory].[Items]
            Q: إيه أغلى صنف؟ -> SELECT TOP 1 [Name] FROM [Inventory].[Items] ORDER BY [Price] DESC
            Q: سعر صنف شيبسي كام؟ -> SELECT [Price] FROM [Inventory].[Items] WHERE [Id] = 12
            Q: أسماء الأقسام إيه؟ -> SELECT [Name] FROM [Inventory].[Categories]
            Q: كام صنف في كل قسم؟ -> SELECT c.[Name], COUNT(*) AS TotalCount FROM [Inventory].[Items] i JOIN [Inventory].[Categories] c ON c.[Id] = i.[CategoryId] GROUP BY c.[Name]
            Q: مين أكتر عميل اشترى؟ -> SELECT TOP 1 c.[Name] FROM [Sales].[Invoices] v JOIN [Sales].[Customers] c ON c.[Id] = v.[CustomerId] GROUP BY c.[Name] ORDER BY SUM(v.[TotalAmount]) DESC

            Database Schema:
            """;

    public async Task<string> FixSqlAsync(
        string userQuestion,
        string schema,
        string failedSql,
        string sqlError,
        IReadOnlyList<ConversationTurn>? history = null,
        CancellationToken cancellationToken = default)
    {
        var sanitizedQuestion = SanitizeQuestionForSql(userQuestion);

        const string systemPrompt =
            "You are an expert Microsoft SQL Server (T-SQL) debugger. Output ONLY the corrected T-SQL query without markdown or explanations.";

        var prompt = $"""
            The following T-SQL query failed with an error. Fix it using ONLY the exact column and `[Schema].[Table]` names from the schema.
            Keep it simple without unnecessary JOINs or WHERE conditions, and use `COUNT(*)` when counting rows.
            Only a single read-only SELECT statement is allowed.

            Database Schema:
            {schema}
            {BuildHistoryBlock(history)}
            User Question: {sanitizedQuestion}
            Failed SQL: {failedSql}
            SQL Server Error: {sqlError}

            Corrected T-SQL Query:
            """;

        var rawResponse = await SendGenerateRequestAsync(prompt, systemPrompt, maxTokens: 120, cancellationToken: cancellationToken);
        return CleanSqlOutput(rawResponse);
    }

    /// <summary>
    /// Builds the "previous conversation" section so the LLM can resolve follow-up questions
    /// (e.g. "اسمهم إيه؟" after "عندنا كام ماكينة في مستودع الشيخ زايد؟") by reusing the previous SQL's tables & filters.
    /// </summary>
    private static string BuildHistoryBlock(IReadOnlyList<ConversationTurn>? history)
    {
        if (history is not { Count: > 0 })
            return string.Empty;

        var sb = new System.Text.StringBuilder();
        sb.AppendLine();
        sb.AppendLine("Previous conversation (oldest first). The new Question may be a FOLLOW-UP that refers to it (e.g. \"اسمهم إيه؟\", \"طب وفي ...؟\", \"وكام واحد منهم ...؟\", \"دول\", \"منهم\", \"فيها\").");
        sb.AppendLine("If it is a follow-up, reuse the SAME table and WHERE filters from the latest previous SQL and change only what the new Question asks for. If it is a new unrelated question, ignore this section.");

        int index = 1;
        foreach (var turn in history)
        {
            var sql = turn.Sql.Length > 300 ? turn.Sql[..300] : turn.Sql;
            sb.AppendLine($"Q{index}: {turn.Question}");
            sb.AppendLine($"SQL{index}: {sql}");
            sb.AppendLine($"Answer{index}: {turn.Answer}");
            index++;
        }

        return sb.ToString();
    }

    /// <summary>
    /// Strips generic container phrases ("في المشروع", "في السيستم", "كنت أريد أن أعرف")
    /// and redundant negated contrasts ("التي تمت، ليس فشلت" -> "التي تمت")
    /// so small SQL models never mistake "في المشروع" for a WHERE filter or latch onto the negated word "فشلت".
    /// </summary>
    private static string SanitizeQuestionForSql(string question)
    {
        var cleaned = Regex.Replace(question, @"\b[إأآا]جمال(?:ي)?\b", "إجمالي", RegexOptions.IgnoreCase);

        // Universal Arabic negated-contrast pattern: when an affirmative clause ("التي تمت", "اللي شغالة", "الناجحين")
        // is followed by a redundant negated antonym ("، ليس فشلت" / "مش العطلانة" / "وليس الملغية"),
        // drop the negated contrast so small 3B models don't latch onto the antonym word across any database domain.
        cleaned = Regex.Replace(
            cleaned,
            @"(?:[،,]\s*(?:و)?(?:ليس|ليست|مش|غير)\s+[\p{IsArabic}\s]{2,22}$|\s+(?:و)?(?:ليس|ليست|مش|غير)\s+(?:التي\s+|اللي\s+)?(?:فشلت|تفشل|فاشل[ةه]|ملغي[ةه]|مرفوض[ةه]|باظت|عطلان[ةه]|موقوف[ةه]|محذوف[ةه]|غايب(?:ة|ين)?)\b)",
            " ",
            RegexOptions.IgnoreCase);

        // "التي لم تفشل" / "اللي مفشلتش" -> "التي تمت"
        cleaned = Regex.Replace(
            cleaned,
            @"\b(?:التي|اللي)?\s*(?:لم\s+تفشل|مفشلتش|ما\s*فشلتش|مش\s+فاشل[ةه]|غير\s+فاشل[ةه])\b",
            "التي تمت",
            RegexOptions.IgnoreCase);

        cleaned = Regex.Replace(
            cleaned,
            @"(?:\b(?:في|بـ|ب|داخل|جوه|كل اللي في)\s*(?:ال)?(?:مشروع|سيستم|نظام|داتا\s*بيز|داتابيز|تابيز|قاعدة\s*البيانات|برنامج|تطبيق|شركة)\b|\b(?:كنت\s*)?(?:أريد|اريد|عايز|عاوز|محتاج)\s*(?:أن|ان)?\s*(?:أعرف|اعرف)?\b|\bعني\b)",
            " ",
            RegexOptions.IgnoreCase);

        cleaned = Regex.Replace(cleaned, @"\s{2,}", " ").Trim();
        return string.IsNullOrWhiteSpace(cleaned) ? question : cleaned;
    }

    /// <summary>
    /// One answer value phrased with the question's own words:
    /// "مين أكتر مكينة عملت مبيعات؟" -> "أكتر مكينة عملت مبيعات هي X." / "إيه أغلى منتج عندنا؟" -> "أغلى منتج هو X."
    /// </summary>
    private static string AnswerWithQuestionTopic(string userQuestion, string value)
    {
        var topic = Regex.Replace(userQuestion, @"[؟?!.،]", " ");
        topic = Regex.Replace(topic,
            @"^\s*(?:(?:كنت\s*)?(?:عايز|عاوز|محتاج)\s*(?:أعرف|اعرف)|ممكن\s+تقولي|ممكن\s+تقول\s+لي|قولي|طب|طيب)\s+", "", RegexOptions.IgnoreCase);
        topic = Regex.Replace(topic, @"^\s*(?:مين|مين\s+هو|مين\s+هي|إيه|ايه|إيه\s+هو|إيه\s+هي|ايه\s+هو|ايه\s+هي|ما\s+هو|ما\s+هي)\s+", "", RegexOptions.IgnoreCase);
        topic = Regex.Replace(topic, @"\s+(?:عندنا|عندي|عندك|في\s+(?:ال)?(?:سيستم|مشروع|داتا\s*بيز))\s*$", "", RegexOptions.IgnoreCase);
        topic = Regex.Replace(topic, @"\s{2,}", " ").Trim();

        var words = topic.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (words.Length < 2 || words.Length > 8)
            return $"الموجود عندك في السيستم هو {value}.";

        // "أكتر مكينة ..." -> the noun after the superlative decides هو / هي ("اسم الماكينة" -> اسم -> هو)
        bool startsWithSuperlative = Regex.IsMatch(words[0],
            @"^(?:أكثر|أكتر|اكثر|اكتر|أغلى|اغلى|أرخص|ارخص|أقل|اقل|أعلى|اعلى|أكبر|اكبر|أصغر|اصغر|أحسن|احسن|أحدث|احدث|أقدم|اقدم|أول|اول|آخر|اخر)$");
        var noun = startsWithSuperlative ? words[1] : words[0];
        bool feminine = noun.EndsWith('ة') || noun.EndsWith('ه');
        return $"{topic} {(feminine ? "هي" : "هو")} {value}.";
    }

    public async Task<string> HumanizeResponseAsync(string userQuestion, string dbResult, CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(userQuestion))
            throw new ArgumentException("User question cannot be empty.", nameof(userQuestion));

        // 1. Fast-path (0 ms, zero hallucinations) for empty DB results "[]"
        if (string.IsNullOrWhiteSpace(dbResult) || dbResult.Trim() == "[]")
        {
            return "ملقتش أي بيانات عن طلبك في السيستم.";
        }

        // 2. Fast-path (0 ms, zero hallucinations) for single scalar values (counts, sums, single fields)
        var scalarValue = TryExtractSingleValue(dbResult);
        if (!string.IsNullOrWhiteSpace(scalarValue))
        {
            // Leading-zero values (phone numbers, codes like "0102...") are text, not quantities
            bool looksLikeCode = scalarValue.Length > 1 && scalarValue[0] == '0' && scalarValue[1] != '.';
            if (!looksLikeCode &&
                decimal.TryParse(scalarValue, System.Globalization.NumberStyles.Number, System.Globalization.CultureInfo.InvariantCulture, out var numericValue))
            {
                // 1500.5000 -> 1500.5 (the TTS later speaks it in Egyptian: "ألف وخمسمية ونص")
                scalarValue = numericValue.ToString("0.##", System.Globalization.CultureInfo.InvariantCulture);

                // Phrase by what was asked — a price/total/average is not a "count"
                if (Regex.IsMatch(userQuestion, @"متوسط"))
                    return $"المتوسط عندك {scalarValue}.";
                if (Regex.IsMatch(userQuestion, @"(?:[إأآا]جمال(?:ي)?|مجموع)") ||
                    (!Regex.IsMatch(userQuestion, @"\b(?:كام|كم|عدد)\b") &&
                     Regex.IsMatch(userQuestion, @"(?:مبيعات|مباعات|مشتريات|إيراد|ايراد|مصاريف|أرباح|ارباح|فلوس)")))
                    return $"الإجمالي عندك وصل {scalarValue} جنيه.";
                if (Regex.IsMatch(userQuestion, @"تكلف"))
                    return $"تكلفته {scalarValue} جنيه.";
                if (Regex.IsMatch(userQuestion, @"(?:سعر|أسعار|اسعار|تمن|ثمن|بكام|بكم)"))
                    return $"سعره {scalarValue} جنيه.";

                var subject = ExtractCountedSubjectFromQuestion(userQuestion);
                if (!string.IsNullOrWhiteSpace(subject))
                {
                    if (long.TryParse(scalarValue, out var countVal))
                    {
                        return FormatEgyptianCount(countVal, subject);
                    }

                    return $"عندك {scalarValue} {subject} في السيستم.";
                }

                if (scalarValue == "0")
                    return "العدد عندك صفر، مفيش أي حاجة مسجلة في السيستم.";

                return $"العدد عندك في السيستم هو {scalarValue}.";
            }

            return AnswerWithQuestionTopic(userQuestion, scalarValue);
        }

        // 3. Fast-path (0 ms, zero hallucinations) for 1 or more named rows (e.g. list of machines, products, locations, branches, doctors)
        // 3a. Fast-path (0 ms) for "name + number" rows (e.g. several products with their prices, or counts per category)
        var namePairs = TryExtractNameNumberPairs(dbResult);
        if (namePairs.Count > 0)
        {
            bool isPrice = Regex.IsMatch(userQuestion, @"(?:سعر|أسعار|اسعار|تمن|ثمن|بكام|بكم|تكلف)");
            bool isMoney = Regex.IsMatch(userQuestion, @"(?:إجمالي|اجمالي|مجموع|مبيعات|مشتريات|إيراد|ايراد|فلوس|مصاريف|فواتير|جنيه)");
            bool isCount = !isMoney && Regex.IsMatch(userQuestion, @"\b[وف]?(?:كام|كم|عدد)");
            var parts = namePairs
                .Take(8)
                .Select(p => isPrice ? $"{p.Name} بـ {p.Value} جنيه"
                    : isMoney ? (p.Name.StartsWith("عملية ", StringComparison.Ordinal) ? $"{p.Name} بمبلغ {p.Value} جنيه" : $"{p.Name} {p.Value} جنيه")
                    : isCount ? $"{p.Name} فيه {p.Value}"
                    : $"{p.Name} {p.Value}");
            var more = namePairs.Count > 8 ? $"، وغيرهم ({namePairs.Count} في الكل)" : "";
            return $"{string.Join("، و", parts)}{more}.";
        }

        // 3b. Fast-path (0 ms) for two text columns (e.g. machine + location, product + category)
        var textPairs = TryExtractTextPairs(dbResult);
        if (textPairs.Count > 0)
        {
            bool isLocation = Regex.IsMatch(userQuestion, @"(?:مكان|فين|موقع|عنوان|موجود|مستودع|مخزن)");
            var parts = textPairs
                .Take(6)
                .Select(p => isLocation ? $"{p.First} في {p.Second}" : $"{p.First}: {p.Second}");
            var more = textPairs.Count > 6 ? $"، وغيرهم ({textPairs.Count} في الكل)" : "";
            return $"{string.Join("، و", parts)}{more}.";
        }

        var namedItems = TryExtractNamedListValues(dbResult);
        if (namedItems.Count == 1)
        {
            return AnswerWithQuestionTopic(userQuestion, namedItems[0]);
        }
        if (namedItems.Count > 1)
        {
            bool isAskingNames = Regex.IsMatch(userQuestion, @"(?:اسم|اسماء|أسماء|اسمهم|اسماهم)");
            if (isAskingNames)
            {
                return namedItems.Count <= 8
                    ? $"أسماءهم عندك هي: {string.Join("، و", namedItems)}."
                    : $"أسماءهم عندك منها: {string.Join("، و", namedItems.Take(6))}، وغيرهم.";
            }

            if (namedItems.Count <= 8)
            {
                return $"موجود عندك في السيستم {namedItems.Count}: {string.Join("، و", namedItems)}.";
            }

            return $"موجود عندك في السيستم {namedItems.Count}، منهم: {string.Join("، و", namedItems.Take(5))}.";
        }

        // 3c. Fast-path (0 ms, zero hallucinations) for arbitrary multi-column rows on ANY database
        var structuredSummary = TryFormatMultiColumnRows(dbResult);
        if (structuredSummary != null)
        {
            return structuredSummary;
        }

        var formattedData = scalarValue ?? dbResult;

        const string systemPrompt =
            "أنت مساعد صوتي مصري لبيانات أي نظام أو شركة. لخّص نتيجة الاستعلام دي بالعامية المصرية الطبيعية والمباشرة في جملة واحدة سريعة بدون أي مقدمات أو كلام زائد وبدون ذكر رموز تقنية.";

        var prompt = $"""
            أمثلة:
            سؤال: كام عدد الفروع؟ | النتيجة: 5
            رد: عندك خمس فروع في السيستم.

            سؤال: إجمالي المبيعات كام؟ | النتيجة: 1500
            رد: إجمالي المبيعات وصل 1500 جنيه.

            سؤال: مين أكتر عميل اشترى؟ | النتيجة: أحمد علي
            رد: أكتر عميل عندك هو أحمد علي.

            سؤال: {userQuestion} | النتيجة: {formattedData}
            رد:
            """;

        try
        {
            var response = await SendGenerateRequestAsync(prompt, systemPrompt, maxTokens: 45, cancellationToken: cancellationToken);
            var cleaned = CleanEgyptianResponse(response, scalarValue, userQuestion);
            return SmallTalk.SafeChatReply(cleaned);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Failed to humanize response via Ollama: {ex.Message}", ex);
        }
    }

    private static string? TryExtractSingleValue(string dbResult)
    {
        if (string.IsNullOrWhiteSpace(dbResult))
            return null;

        try
        {
            using var doc = JsonDocument.Parse(dbResult);
            if (doc.RootElement.ValueKind == JsonValueKind.Array && doc.RootElement.GetArrayLength() == 1)
            {
                var firstRow = doc.RootElement[0];
                if (firstRow.ValueKind == JsonValueKind.Object)
                {
                    var props = firstRow.EnumerateObject().ToList();
                    if (props.Count == 1)
                    {
                        // Aggregate over 0 matching rows returns [{"TotalSales":null}] -> treat as "0" so LLM never hallucinates a number!
                        if (props[0].Value.ValueKind == JsonValueKind.Null)
                            return "0";

                        return props[0].Value.ToString();
                    }
                }
            }
        }
        catch { }

        return null;
    }

    /// <summary>Rows that are exactly one text value + one number, e.g. [{"Name":"Pepsi","Price":25.5}, ...].</summary>
    private static List<(string Name, string Value)> TryExtractNameNumberPairs(string dbResult)
    {
        var pairs = new List<(string Name, string Value)>();
        try
        {
            using var doc = JsonDocument.Parse(dbResult);
            if (doc.RootElement.ValueKind != JsonValueKind.Array || doc.RootElement.GetArrayLength() == 0)
                return [];

            foreach (var row in doc.RootElement.EnumerateArray())
            {
                if (row.ValueKind != JsonValueKind.Object)
                    return [];

                var props = row.EnumerateObject().ToList();
                if (props.Count != 2)
                    return [];

                var text = props.FirstOrDefault(p => p.Value.ValueKind == JsonValueKind.String);
                var number = props.FirstOrDefault(p => p.Value.ValueKind == JsonValueKind.Number);
                if (text.Value.ValueKind != JsonValueKind.String || number.Value.ValueKind != JsonValueKind.Number)
                    return [];

                // Primary or foreign keys (Id, LocationId, MachineId, etc.) are NOT quantitative values
                if (number.Name.Equals("Id", StringComparison.OrdinalIgnoreCase) ||
                    number.Name.EndsWith("Id", StringComparison.OrdinalIgnoreCase))
                    return [];

                var name = text.Value.GetString()?.Trim();
                if (string.IsNullOrWhiteSpace(name))
                    return [];

                if (TryFormatEgyptianIsoDate(name, out var spokenDate))
                    name = $"عملية {spokenDate}";

                pairs.Add((name, number.Value.GetDecimal().ToString("0.##", System.Globalization.CultureInfo.InvariantCulture)));
            }
        }
        catch
        {
            return [];
        }

        return pairs;
    }

    /// <summary>Rows that are exactly two text values, e.g. [{"MachineName":"مكينة 2","LocationName":"الدور الأرضي"}, ...].</summary>
    private static List<(string First, string Second)> TryExtractTextPairs(string dbResult)
    {
        var pairs = new List<(string First, string Second)>();
        try
        {
            using var doc = JsonDocument.Parse(dbResult);
            if (doc.RootElement.ValueKind != JsonValueKind.Array || doc.RootElement.GetArrayLength() == 0)
                return [];

            foreach (var row in doc.RootElement.EnumerateArray())
            {
                if (row.ValueKind != JsonValueKind.Object)
                    return [];

                var textProps = row.EnumerateObject().Where(p => p.Value.ValueKind == JsonValueKind.String).ToList();
                if (textProps.Count != 2)
                    return [];

                var first = textProps[0].Value.GetString()?.Trim();
                var second = textProps[1].Value.GetString()?.Trim();
                if (string.IsNullOrWhiteSpace(first) || string.IsNullOrWhiteSpace(second))
                    return [];

                pairs.Add((first, second));
            }
        }
        catch { }

        return pairs;
    }

    private static List<string> TryExtractNamedListValues(string dbResult)
    {
        if (string.IsNullOrWhiteSpace(dbResult))
            return [];

        try
        {
            using var doc = JsonDocument.Parse(dbResult);
            if (doc.RootElement.ValueKind != JsonValueKind.Array || doc.RootElement.GetArrayLength() == 0)
                return [];

            var results = new List<string>();
            foreach (var row in doc.RootElement.EnumerateArray())
            {
                if (row.ValueKind != JsonValueKind.Object)
                    return [];

                var props = row.EnumerateObject().ToList();
                if (props.Count == 0)
                    continue;

                // Prefer any property containing "Name" or "Title", or if there's only 1 property in the row
                var nameProp = props.FirstOrDefault(p =>
                    p.Name.Contains("Name", StringComparison.OrdinalIgnoreCase) ||
                    p.Name.Contains("Title", StringComparison.OrdinalIgnoreCase));

                if (nameProp.Value.ValueKind == JsonValueKind.String)
                {
                    var val = nameProp.Value.GetString()?.Trim();
                    if (!string.IsNullOrWhiteSpace(val))
                        results.Add(val);
                }
                else if (props.Count == 1 && props[0].Value.ValueKind == JsonValueKind.String)
                {
                    var val = props[0].Value.GetString()?.Trim();
                    if (!string.IsNullOrWhiteSpace(val))
                        results.Add(val);
                }
                else
                {
                    return [];
                }
            }

            return results.Distinct(StringComparer.OrdinalIgnoreCase).ToList();
        }
        catch
        {
            return [];
        }
    }

    /// <summary>
    /// Universal deterministic formatter for multi-column JSON rows so small 3B LLMs never garble Arabic summaries.
    /// Picks human-meaningful non-ID columns (up to 3 per row) and reads up to 5 rows clearly in Egyptian Arabic.
    /// </summary>
    private static string? TryFormatMultiColumnRows(string dbResult)
    {
        if (string.IsNullOrWhiteSpace(dbResult))
            return null;

        try
        {
            using var doc = JsonDocument.Parse(dbResult);
            if (doc.RootElement.ValueKind != JsonValueKind.Array || doc.RootElement.GetArrayLength() == 0)
                return null;

            var rowSummaries = new List<string>();
            int totalRows = doc.RootElement.GetArrayLength();

            foreach (var row in doc.RootElement.EnumerateArray().Take(5))
            {
                if (row.ValueKind != JsonValueKind.Object)
                    return null;

                var values = new List<string>();
                bool hasDate = false;
                foreach (var prop in row.EnumerateObject())
                {
                    if (prop.Name.Equals("Id", StringComparison.OrdinalIgnoreCase) ||
                        prop.Name.EndsWith("Id", StringComparison.OrdinalIgnoreCase) ||
                        Regex.IsMatch(prop.Name, @"^(?:Status|State|Type|PaymentMethod|PaymentReference|SaleNo|AttachmentPath|SortOrder|Priority|RowVersion)$", RegexOptions.IgnoreCase))
                        continue;

                    if (prop.Value.ValueKind == JsonValueKind.Null || prop.Value.ValueKind == JsonValueKind.Undefined)
                        continue;

                    string text = prop.Value.ValueKind switch
                    {
                        JsonValueKind.String => prop.Value.GetString()?.Trim() ?? "",
                        JsonValueKind.Number => prop.Value.TryGetDecimal(out var dec)
                            ? dec.ToString("0.##", System.Globalization.CultureInfo.InvariantCulture)
                            : prop.Value.ToString(),
                        JsonValueKind.True => "نعم",
                        JsonValueKind.False => "لأ",
                        _ => ""
                    };

                    if (string.IsNullOrWhiteSpace(text) || Guid.TryParse(text, out _))
                        continue;

                    if (TryFormatEgyptianIsoDate(text, out var spokenDate))
                    {
                        if (hasDate)
                            continue;
                        hasDate = true;
                        text = spokenDate;
                    }
                    else if (prop.Value.ValueKind == JsonValueKind.Number &&
                             Regex.IsMatch(prop.Name, @"(?:Amount|Price|Cost|Total|Value|Balance)", RegexOptions.IgnoreCase))
                        text = $"بمبلغ {text} جنيه";

                    values.Add(text);
                    if (values.Count >= 3)
                        break;
                }

                if (values.Count > 0)
                    rowSummaries.Add(string.Join("، ", values));
            }

            if (rowSummaries.Count == 0)
                return null;

            if (totalRows == 1)
                return $"الموجود عندك في السيستم هو: {rowSummaries[0]}.";

            var more = totalRows > 5 ? $"، وغيرهم من إجمالي {totalRows}" : "";
            return $"موجود عندك {totalRows} في السيستم: {string.Join("، و", rowSummaries)}{more}.";
        }
        catch
        {
            return null;
        }
    }

    private static readonly string[] ArabicMonthNames =
        ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"];

    private static bool TryFormatEgyptianIsoDate(string raw, out string spokenDate)
    {
        spokenDate = string.Empty;
        if (raw.Length >= 10 && Regex.IsMatch(raw, @"^\d{4}-\d{2}-\d{2}(?:[T\s]\d{2}:\d{2})?") &&
            DateTime.TryParse(raw, System.Globalization.CultureInfo.InvariantCulture, System.Globalization.DateTimeStyles.None, out var dt))
        {
            spokenDate = $"يوم {dt.Day} {ArabicMonthNames[dt.Month - 1]}";
            return true;
        }
        return false;
    }

    private static string CleanEgyptianResponse(string response, string? expectedScalarValue, string userQuestion)
    {
        if (string.IsNullOrWhiteSpace(response))
            return string.Empty;

        var cleaned = response.Trim();

        // Strip any accidental Chinese/Japanese/Korean characters
        cleaned = Regex.Replace(cleaned, @"[\u4E00-\u9FFF\u3400-\u4DBF]+", "");

        // If the model echoed "النتيجة:" or "رد:", take only the final answer part
        if (cleaned.Contains("النتيجة:"))
        {
            cleaned = cleaned.Split("النتيجة:").Last().Trim();
        }
        if (cleaned.StartsWith("رد:", StringComparison.OrdinalIgnoreCase))
        {
            cleaned = cleaned["رد:".Length..].Trim();
        }

        // Replace common non-Egyptian dialect words with authentic Egyptian colloquial equivalents
        cleaned = cleaned
            .Replace("نهائياً", "")
            .Replace("نهائيا", "")
            .Replace("إنتبه يا راجل،", "")
            .Replace("انتبه يا راجل،", "")
            .Replace("إنتبه يا راجل", "")
            .Replace("انتبه يا راجل", "")
            .Replace("يا باشا", "")
            .Replace("ياباشا", "")
            .Replace("في التابيز عني", "في السيستم")
            .Replace("في التابيز", "في السيستم")
            .Replace("ماعندك ", "معندكش ")
            .Replace("ما عندك ", "معندكش ")
            .Replace("ماعندنا ", "معندناش ")
            .Replace("مافي ", "مفيش ")
            .Replace("ما في ", "مفيش ")
            .Replace("هيك", "كده")
            .Replace("هلا", "أهلاً")
            .Replace("شو ", "إيه ")
            .Replace("بدك", "عايز")
            .Replace("ماكينات", "مكنات")
            .Replace("ماكينة", "مكنة")
            .Replace("مكينة", "مكنة")
            .Replace("حالياً", "دلوقتي")
            .Replace("مطابقة لطلبك", "عن طلبك")
            .Replace("لا يوجد", "مفيش")
            .Replace("لا توجد", "مفيش");

        cleaned = cleaned.Trim('"', ' ', '\n', '\r', '،', ',', '.');
        if (!cleaned.EndsWith('.'))
            cleaned += ".";

        // Safeguard: if DB returned a specific number (e.g. 20) and the 3B model hallucinated "مفيش معلومات" or omitted the number
        if (!string.IsNullOrWhiteSpace(expectedScalarValue) &&
            (cleaned.Contains("مفيش معلومات", StringComparison.OrdinalIgnoreCase) ||
             cleaned.Contains("لا توجد معلومات", StringComparison.OrdinalIgnoreCase) ||
             !cleaned.Contains(expectedScalarValue, StringComparison.OrdinalIgnoreCase)))
        {
            var subject = ExtractCountedSubjectFromQuestion(userQuestion);
            if (!string.IsNullOrWhiteSpace(subject) && long.TryParse(expectedScalarValue, out var countVal))
            {
                return FormatEgyptianCount(countVal, subject);
            }

            return $"العدد عندك في السيستم هو {expectedScalarValue}.";
        }

        return cleaned;
    }

    private static string FormatEgyptianCount(long count, string rawSubject)
    {
        var subject = rawSubject.Trim();
        if (subject.Contains("ماكين") || subject.Contains("مكين"))
            subject = "مكنة";

        bool isFem = subject.EndsWith('ة') || subject.EndsWith('ه') || subject.EndsWith('ى');

        if (count == 0)
        {
            return $"مفيش ولا {subject} مسجل في السيستم دلوقتي.";
        }

        if (count == 1)
        {
            return $"عندك {subject} {(isFem ? "واحدة" : "واحد")} بس في السيستم.";
        }

        if (count == 2)
        {
            if (subject == "مكنة") return "عندك مكنتين في السيستم.";
            if (subject == "مستودع") return "عندك مستودعين في السيستم.";
            if (subject == "منتج") return "عندك منتجين في السيستم.";
            if (subject == "عميل") return "عندك عميلين في السيستم.";
            if (subject == "فرع") return "عندك فرعين في السيستم.";
            if (subject == "طلب") return "عندك طلبين في السيستم.";
            if (subject == "فاتورة") return "عندك فاتورتين في السيستم.";
            if (subject == "طالب") return "عندك طالبين في السيستم.";
            if (subject == "دكتور") return "عندك دكتورين في السيستم.";
            if (subject == "جهاز") return "عندك جهازين في السيستم.";
            if (subject.EndsWith('ة') && subject.Length >= 3)
                return $"عندك {subject[..^1]}تين في السيستم.";
            return $"عندك اتنين {subject} في السيستم.";
        }

        if (count >= 3 && count <= 10)
        {
            string countWord = count switch
            {
                3 => "تلات",
                4 => "أربع",
                5 => "خمس",
                6 => "ست",
                7 => "سبع",
                8 => "تمن",
                9 => "تسع",
                10 => "عشر",
                _ => count.ToString()
            };

            // Generic Arabic plural rule: feminine ending in ة -> ات, with common Egyptian broken plurals & loanwords
            string plural = subject switch
            {
                "نسخة" or "نسخه" => "نسخ",
                "علبة" or "علبه" => "علب",
                "قطعة" or "قطعه" => "قطع",
                "رخصة" or "رخصه" => "رخص",
                "غرفة" or "غرفه" => "غرف",
                "أوضة" or "اوضة" or "اوضه" => "أوض",
                "شقة" or "شقه" => "شقق",
                "شنطة" or "شنطه" => "شنط",
                "كرتونة" or "كرتونه" => "كراتين",
                "منتج" => "منتجات",
                "مستودع" => "مستودعات",
                "مخزن" => "مخازن",
                "عميل" => "عملاء",
                "فرع" => "فروع",
                "طلب" => "طلبات",
                "طالب" => "طلبة",
                "دكتور" => "دكاترة",
                "مريض" => "مرضى",
                "جهاز" => "أجهزة",
                "صنف" => "أصناف",
                "قسم" => "أقسام",
                "كارت" => "كروت",
                "موظف" => "موظفين",
                "مورد" => "موردين",
                "مدرس" => "مدرسين",
                "تابلت" => "أجهزة تابلت",
                "لابتوب" => "أجهزة لابتوب",
                "موبايل" => "موبايلات",
                "راوتر" => "راوترات",
                "سيرفر" => "سيرفرات",
                _ when isFem && (subject.EndsWith('ة') || subject.EndsWith('ه')) => subject[..^1] + "ات",
                _ => subject
            };

            return $"عندك {countWord} {plural} في السيستم.";
        }

        return $"عندك {count} {subject} في السيستم.";
    }

    private static string? ExtractCountedSubjectFromQuestion(string question)
    {
        var match = Regex.Match(question, @"(?:كم|كام|عدد)\s+(?<subject>[\p{L}\p{Mn}]+)", RegexOptions.IgnoreCase);
        if (match.Success)
        {
            var word = match.Groups["subject"].Value.Trim();
            // Words that are not a real counted noun (e.g. "وكام واحد منهم شغال؟")
            string[] notASubject = ["عدد", "واحد", "واحده", "واحدة", "حد", "حاجة", "حاجه", "مرة", "مره"];
            if (!notASubject.Contains(word, StringComparer.OrdinalIgnoreCase))
                return word;
        }
        return null;
    }

    private async Task<string> SendGenerateRequestAsync(
        string prompt,
        string? systemPrompt = null,
        int maxTokens = 80,
        CancellationToken cancellationToken = default,
        bool stopAtFrom = false)
    {
        for (int attempt = 0; ; attempt++)
        {
            try
            {
                return await SendGenerateRequestCoreAsync(prompt, systemPrompt, maxTokens, cancellationToken, stopAtFrom);
            }
            catch (Exception ex) when (attempt == 0 && !cancellationToken.IsCancellationRequested &&
                                       (ex is HttpRequestException || ex is IOException || ex.InnerException is IOException))
            {
                // A pooled keep-alive socket may have been reset after an earlier streamed stop; retry once immediately
                await Task.Delay(150, cancellationToken);
            }
        }
    }

    private async Task<string> SendGenerateRequestCoreAsync(
        string prompt,
        string? systemPrompt,
        int maxTokens,
        CancellationToken cancellationToken,
        bool stopAtFrom)
    {
        try
        {
            var requestPayload = new OllamaGenerateRequest
            {
                Model = _modelName,
                System = systemPrompt,
                Prompt = prompt,
                // Streamed so we can stop reading (and abort generation) as soon as the answer is complete.
                // NOTE: Ollama's own "stop" option is NOT used — it crashes some models (e.g. qwen2.5:3b) on long prompts.
                Stream = true,
                KeepAlive = "30m",
                Options = new OllamaOptions
                {
                    Temperature = 0.0,
                    NumCtx = ContextWindowTokens,
                    NumPredict = maxTokens
                }
            };

            using var request = new HttpRequestMessage(HttpMethod.Post, "/api/generate")
            {
                Content = JsonContent.Create(requestPayload)
            };

            // Disposing the response closes the connection, which makes Ollama stop generating immediately
            using var response = await _httpClient.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellationToken);
            if (!response.IsSuccessStatusCode)
            {
                var errorBody = await response.Content.ReadAsStringAsync(cancellationToken);
                throw new InvalidOperationException(
                    $"Ollama returned HTTP {(int)response.StatusCode} ({response.StatusCode}): {errorBody}");
            }

            await using var stream = await response.Content.ReadAsStreamAsync(cancellationToken);
            using var reader = new StreamReader(stream);
            var text = new System.Text.StringBuilder();

            while (await reader.ReadLineAsync(cancellationToken) is { } line)
            {
                if (string.IsNullOrWhiteSpace(line))
                    continue;

                var chunk = JsonSerializer.Deserialize<OllamaGenerateResponse>(line);
                if (chunk == null)
                    continue;

                if (!string.IsNullOrWhiteSpace(chunk.Error))
                    throw new InvalidOperationException($"Ollama error: {chunk.Error}");

                text.Append(chunk.Response);

                // Client-side stop: the model finished its answer and started a new example / paragraph
                var current = text.ToString();
                var stopIndex = FindStopMarker(current);
                if (stopAtFrom && current.Contains("SELECT", StringComparison.OrdinalIgnoreCase) &&
                    FromKeywordPattern.Match(current) is { Success: true } fromMatch &&
                    (stopIndex < 0 || fromMatch.Index < stopIndex))
                {
                    stopIndex = fromMatch.Index;
                }

                if (stopIndex >= 0)
                {
                    current = current[..stopIndex];
                    if (!string.IsNullOrWhiteSpace(current))
                        return current;
                }

                if (chunk.Done)
                    break;
            }

            var result = text.ToString();
            if (string.IsNullOrWhiteSpace(result))
                throw new InvalidOperationException("Ollama returned an empty response.");

            return result;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (TaskCanceledException ex)
        {
            throw new InvalidOperationException(
                "Ollama request timed out while processing the prompt.", ex);
        }
        catch (HttpRequestException ex)
        {
            throw new InvalidOperationException(
                $"Network error communicating with Ollama at http://localhost:11434: {ex.Message}", ex);
        }
    }

    private static readonly string[] StopMarkers = ["\nQ:", "\n\n"];

    /// <summary>
    /// Index where the answer ends (start of a new few-shot "Q:" line or a blank line), ignoring leading whitespace.
    /// Returns -1 while the answer is still being generated.
    /// </summary>
    private static int FindStopMarker(string text)
    {
        int contentStart = 0;
        while (contentStart < text.Length && char.IsWhiteSpace(text[contentStart]))
            contentStart++;

        int best = -1;
        foreach (var marker in StopMarkers)
        {
            var index = text.IndexOf(marker, contentStart, StringComparison.Ordinal);
            if (index > contentStart && (best < 0 || index < best))
                best = index;
        }

        return best;
    }

    private static string CleanSqlOutput(string rawSql)
    {
        if (string.IsNullOrWhiteSpace(rawSql))
            return string.Empty;

        var cleaned = rawSql.Trim();

        var fenceMatch = Regex.Match(cleaned, @"```(?:sql|tsql)?\s*([\s\S]*?)\s*```", RegexOptions.IgnoreCase);
        if (fenceMatch.Success)
        {
            cleaned = fenceMatch.Groups[1].Value.Trim();
        }

        cleaned = cleaned.Replace("`", "");

        // Drop SQL line comments the model sometimes appends ("-- Assuming Status 1 means ...")
        cleaned = Regex.Replace(cleaned, @"--[^\r\n]*", " ");

        // Strip any accidental Chinese characters that Qwen might insert in string literals
        cleaned = Regex.Replace(cleaned, @"[\u4E00-\u9FFF\u3400-\u4DBF]+", "");

        var selectMatch = Regex.Match(cleaned, @"\b(SELECT|WITH)\b[\s\S]*", RegexOptions.IgnoreCase);
        if (selectMatch.Success)
        {
            cleaned = selectMatch.Value.Trim();
        }

        // Drop any explanation / extra few-shot examples the model appended after the query
        foreach (var marker in new[] { "\n\n", "\nQ:", " Q:" })
        {
            var markerIndex = cleaned.IndexOf(marker, StringComparison.Ordinal);
            if (markerIndex > 0)
            {
                cleaned = cleaned[..markerIndex].Trim();
            }
        }

        // The model may echo the few-shot arrow format ("... -> SELECT ...")
        var arrowIndex = cleaned.IndexOf("->", StringComparison.Ordinal);
        if (arrowIndex >= 0 && Regex.IsMatch(cleaned[(arrowIndex + 2)..], @"^\s*(SELECT|WITH)\b", RegexOptions.IgnoreCase))
        {
            cleaned = cleaned[(arrowIndex + 2)..].Trim();
        }

        return cleaned;
    }

    private sealed class OllamaGenerateRequest
    {
        [JsonPropertyName("model")]
        public string Model { get; set; } = string.Empty;

        [JsonPropertyName("system")]
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        public string? System { get; set; }

        [JsonPropertyName("prompt")]
        public string Prompt { get; set; } = string.Empty;

        [JsonPropertyName("stream")]
        public bool Stream { get; set; }

        [JsonPropertyName("keep_alive")]
        public string KeepAlive { get; set; } = "30m";

        // Reasoning models (qwen3, qwen3.5, ...) "think" for hundreds of tokens before answering — far too slow for voice.
        [JsonPropertyName("think")]
        public bool Think { get; set; }

        [JsonPropertyName("options")]
        public OllamaOptions? Options { get; set; }
    }

    private sealed class OllamaOptions
    {
        [JsonPropertyName("temperature")]
        public double Temperature { get; set; } = 0.0;

        [JsonPropertyName("num_ctx")]
        public int NumCtx { get; set; } = 1024;

        [JsonPropertyName("num_predict")]
        public int NumPredict { get; set; } = 80;

    }

    private sealed class OllamaGenerateResponse
    {
        [JsonPropertyName("response")]
        public string Response { get; set; } = string.Empty;

        [JsonPropertyName("done")]
        public bool Done { get; set; }

        [JsonPropertyName("error")]
        public string? Error { get; set; }
    }
}
