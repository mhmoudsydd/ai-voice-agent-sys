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

    public async Task<string> GenerateSqlAsync(string userQuestion, string schema, CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(userQuestion))
            throw new ArgumentException("User question cannot be empty.", nameof(userQuestion));

        if (string.IsNullOrWhiteSpace(schema))
            throw new ArgumentException("Database schema cannot be empty.", nameof(schema));

        var sanitizedQuestion = SanitizeQuestionForSql(userQuestion);

        const string systemPrompt =
            "You are an expert Microsoft SQL Server (T-SQL) generator. Return ONLY raw executable T-SQL without markdown or explanations.";

        var prompt = $"""
            Convert the user's question into the SIMPLEST possible Microsoft SQL Server T-SQL SELECT query using ONLY the exact tables and column names in the provided schema.

            Strict T-SQL Rules:
            1. Output ONLY the raw SQL query. No markdown, no backticks (`), no explanations.
            2. Always use the exact two-part `[Schema].[Table]` name shown in the schema for every FROM and JOIN clause.
            3. Keep the query SIMPLE: query ONLY the single main table needed. Do NOT add `JOIN` or `WHERE` clauses unless the user explicitly asks for a specific filter.
            4. Respect column data types shown in parentheses (e.g. `Status(int)`, `IsActive(bit)`). NEVER compare an `(int)` column to a string like `'Active'`.
            5. When counting rows in a table, ALWAYS use `SELECT COUNT(*) AS TotalCount FROM [Schema].[Table]` with NO WHERE clause.
            6. NEVER use 3-part column names `[Schema].[Table].[Column]` or `[Schema].[Column]`. Use `[Column]` alone or `TableAlias.[Column]`.
            7. Match the Arabic/Egyptian concept in the user's question to the closest English `[Schema].[Table]` name and `-- Examples:` shown in the schema (for example, "مكان/أماكن/موقع" -> a Locations/Branches table, "مكن/ماكينة" -> a Machines table, "وجبة/صنف/منتج" -> a Products/MenuItems table, "طلب/بيعة" -> an Orders/Sales table).
            8. If a `DB VALUE MATCH:` line is shown in the schema, use the exact Foreign Key filter (e.g. `[CurrentLocationId] = 5`) or table/column specified in `DB VALUE MATCH:` instead of filtering another table's `Name` column! Always prefix Arabic string literals with `N` (e.g. `N'%...%'`).

            Database Schema:
            {schema}

            Question: {sanitizedQuestion}
            T-SQL Query:
            """;

        try
        {
            var rawResponse = await SendGenerateRequestAsync(prompt, systemPrompt, maxTokens: 80, cancellationToken: cancellationToken);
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

    public async Task<string> FixSqlAsync(string userQuestion, string schema, string failedSql, string sqlError, CancellationToken cancellationToken = default)
    {
        var sanitizedQuestion = SanitizeQuestionForSql(userQuestion);

        const string systemPrompt =
            "You are an expert Microsoft SQL Server (T-SQL) debugger. Output ONLY the corrected T-SQL query without markdown or explanations.";

        var prompt = $"""
            The following T-SQL query failed with an error. Fix it using ONLY the exact column and `[Schema].[Table]` names from the schema.
            Keep it simple without unnecessary JOINs or WHERE conditions, and use `COUNT(*)` when counting rows.

            Database Schema:
            {schema}

            User Question: {sanitizedQuestion}
            Failed SQL: {failedSql}
            SQL Server Error: {sqlError}

            Corrected T-SQL Query:
            """;

        var rawResponse = await SendGenerateRequestAsync(prompt, systemPrompt, maxTokens: 80, cancellationToken: cancellationToken);
        return CleanSqlOutput(rawResponse);
    }

    /// <summary>
    /// Strips generic container phrases ("في المشروع", "في السيستم", "كنت أريد أن أعرف")
    /// so small SQL models never mistake "في المشروع" for a WHERE Name LIKE '%مشروع%' filter.
    /// </summary>
    private static string SanitizeQuestionForSql(string question)
    {
        var cleaned = Regex.Replace(
            question,
            @"(?:\b(?:في|بـ|ب|داخل|جوه|كل اللي في)\s*(?:ال)?(?:مشروع|سيستم|نظام|داتا\s*بيز|داتابيز|تابيز|قاعدة\s*البيانات|برنامج|تطبيق|شركة)\b|\b(?:كنت\s*)?(?:أريد|اريد|عايز|عاوز|محتاج)\s*(?:أن|ان)?\s*(?:أعرف|اعرف)\b|\bعني\b)",
            " ",
            RegexOptions.IgnoreCase);

        cleaned = Regex.Replace(cleaned, @"\s{2,}", " ").Trim();
        return string.IsNullOrWhiteSpace(cleaned) ? question : cleaned;
    }

    public async Task<string> HumanizeResponseAsync(string userQuestion, string dbResult, CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(userQuestion))
            throw new ArgumentException("User question cannot be empty.", nameof(userQuestion));

        // 1. Fast-path (0 ms, zero hallucinations) for empty DB results "[]"
        if (string.IsNullOrWhiteSpace(dbResult) || dbResult.Trim() == "[]")
        {
            return "ملقتش أي بيانات مطابقة لطلبك في السيستم.";
        }

        // 2. Fast-path (0 ms, zero hallucinations) for single scalar values (counts, sums, single fields)
        var scalarValue = TryExtractSingleValue(dbResult);
        if (!string.IsNullOrWhiteSpace(scalarValue))
        {
            if (int.TryParse(scalarValue, out _) || decimal.TryParse(scalarValue, out _))
            {
                var subject = ExtractCountedSubjectFromQuestion(userQuestion);
                if (!string.IsNullOrWhiteSpace(subject))
                {
                    return scalarValue == "0"
                        ? $"مفيش أي {subject} مسجل في السيستم حالياً."
                        : $"عندك {scalarValue} {subject} في السيستم.";
                }

                return $"العدد المسجل عندك في السيستم هو {scalarValue}.";
            }

            return $"الموجود عندك في السيستم هو {scalarValue}.";
        }

        // 3. Fast-path (0 ms, zero hallucinations) for 1 or more named rows (e.g. list of machines, products, locations, branches, doctors)
        var namedItems = TryExtractNamedListValues(dbResult);
        if (namedItems.Count == 1)
        {
            return $"الموجود عندك في السيستم هو {namedItems[0]}.";
        }
        if (namedItems.Count > 1)
        {
            if (namedItems.Count <= 8)
            {
                return $"موجود عندك في السيستم {namedItems.Count}: {string.Join("، و", namedItems)}.";
            }

            return $"موجود عندك في السيستم {namedItems.Count}، منهم: {string.Join("، و", namedItems.Take(5))}.";
        }

        var formattedData = scalarValue ?? dbResult;

        const string systemPrompt =
            "أنتِ مساعدة صوتية مصرية تتكلمين باللهجة المصرية العامية البسيطة والواضحة. ضعي النتيجة المعطاة في جملة مصرية قصيرة ومباشرة بدون إضافة أي كلمات زائدة.";

        var prompt = $"""
            أمثلة على طريقة الرد باللهجة المصرية العامية:
            سؤال: عندي كام ماكينة في المشروع؟ | النتيجة: 20
            رد: عندك 20 ماكينة في السيستم.

            سؤال: كام عدد المنتجات؟ | النتيجة: 45
            رد: موجود عندنا 45 منتج في السيستم.

            سؤال: كام إجمالي المبيعات؟ | النتيجة: 1500
            رد: إجمالي المبيعات عندك وصل 1500 جنيه.

            سؤال: {userQuestion} | النتيجة: {formattedData}
            رد:
            """;

        try
        {
            var response = await SendGenerateRequestAsync(prompt, systemPrompt, maxTokens: 45, cancellationToken: cancellationToken);
            return CleanEgyptianResponse(response, scalarValue, userQuestion);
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
                        return props[0].Value.ToString();
                    }
                }
            }
        }
        catch { }

        return null;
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
            .Replace("مكينة", "ماكينة");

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
            if (!string.IsNullOrWhiteSpace(subject))
            {
                return $"عندك {expectedScalarValue} {subject} في السيستم.";
            }

            return $"العدد الموجود عندك في السيستم هو {expectedScalarValue}.";
        }

        return cleaned;
    }

    private static string? ExtractCountedSubjectFromQuestion(string question)
    {
        var match = Regex.Match(question, @"(?:كم|كام|عدد)\s+(?<subject>[\p{IsArabic}]+)", RegexOptions.IgnoreCase);
        if (match.Success)
        {
            var word = match.Groups["subject"].Value.Trim();
            if (!word.Equals("عدد", StringComparison.OrdinalIgnoreCase))
                return word;
        }
        return null;
    }

    private async Task<string> SendGenerateRequestAsync(
        string prompt,
        string? systemPrompt = null,
        int maxTokens = 80,
        CancellationToken cancellationToken = default)
    {
        try
        {
            var requestPayload = new OllamaGenerateRequest
            {
                Model = _modelName,
                System = systemPrompt,
                Prompt = prompt,
                Stream = false,
                KeepAlive = "30m",
                Options = new OllamaOptions
                {
                    Temperature = 0.0,
                    NumCtx = 1024, // Compact 1024 context window for ultra-fast prefill (<0.3s)
                    NumPredict = maxTokens
                }
            };

            using var response = await _httpClient.PostAsJsonAsync("/api/generate", requestPayload, cancellationToken);
            if (!response.IsSuccessStatusCode)
            {
                var errorBody = await response.Content.ReadAsStringAsync(cancellationToken);
                throw new InvalidOperationException(
                    $"Ollama returned HTTP {(int)response.StatusCode} ({response.StatusCode}): {errorBody}");
            }

            var result = await response.Content.ReadFromJsonAsync<OllamaGenerateResponse>(cancellationToken: cancellationToken);
            if (result == null || string.IsNullOrWhiteSpace(result.Response))
                throw new InvalidOperationException("Ollama returned an empty response.");

            return result.Response;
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

        // Strip any accidental Chinese characters that Qwen might insert in string literals
        cleaned = Regex.Replace(cleaned, @"[\u4E00-\u9FFF\u3400-\u4DBF]+", "");

        var selectMatch = Regex.Match(cleaned, @"\b(SELECT|WITH)\b[\s\S]*", RegexOptions.IgnoreCase);
        if (selectMatch.Success)
        {
            cleaned = selectMatch.Value.Trim();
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
    }
}
