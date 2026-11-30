using System.Data;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using Dapper;
using Microsoft.Data.SqlClient;

namespace Ai_Voice_Agent_Floating.Services;

public class DatabaseService
{
    private string _connectionString;
    private Dictionary<string, string>? _tableSchemaMap;
    private Dictionary<string, HashSet<string>>? _tableColumnsMap;
    private Dictionary<string, Dictionary<string, string>>? _tableColumnTypesMap;
    private Dictionary<string, string>? _tablePrimaryKeyMap;
    private Dictionary<string, List<ForeignKeyInfo>>? _tableForeignKeysMap;
    private Dictionary<string, List<EntityValueItem>>? _tableEntityValuesMap;
    // Key: "TableName.ColumnName" (case-insensitive) -> (CodeString -> ArabicMeaning), loaded from & saved to database-notes-<DB>.txt
    private Dictionary<string, Dictionary<string, string>>? _numericCodeMappingsMap;
    private Dictionary<string, string>? _formattedTableLines;
    private Dictionary<string, string>? _tableSampleDataMap;
    private string? _allTablesDirectoryLine;
    private string? _cachedSchema;
    private readonly SemaphoreSlim _schemaLoadLock = new(1, 1);

    // Safety limits: the agent may run against ANY production database
    private const int QueryTimeoutSeconds = 20;
    private const int MaxResultRows = 50;

    private static readonly JsonSerializerOptions ReadableJsonOptions = new()
    {
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping
    };

    private static readonly Regex ForbiddenSqlKeywords = new(
        @"\b(INSERT|UPDATE|DELETE|MERGE|DROP|ALTER|CREATE|TRUNCATE|EXEC|EXECUTE|GRANT|REVOKE|DENY|BACKUP|RESTORE|SHUTDOWN|DBCC|INTO|WAITFOR|OPENROWSET|OPENQUERY|OPENDATASOURCE|OPENXML|BULK|RECONFIGURE|KILL)\b|\b(?:xp|sp)_\w+",
        RegexOptions.IgnoreCase | RegexOptions.Compiled);

    // Conversational Context Memory across consecutive voice turns (e.g. "عندنا كام ماكينة في مستودع الشيخ زايد؟" -> "ممكن تقولي اسمهم إيه؟")
    private string? _lastResolvedTargetTable;
    private List<(string TableName, EntityValueItem Entity)>? _lastResolvedMatchedEntities;

    // SQL returning the primary keys of the rows the previous answer talked about
    // (e.g. the machines in a given warehouse), so "وفيهم منتجات إيه؟" can be scoped to exactly those rows.
    private string? _lastResolvedIdSubquery;

    private static readonly HashSet<string> SystemTablesToIgnore = new(StringComparer.OrdinalIgnoreCase)
    {
        "sysdiagrams",
        "__EFMigrationsHistory",
        "__MigrationHistory"
    };

    private static readonly HashSet<string> NoiseColumnsToIgnore = new(StringComparer.OrdinalIgnoreCase)
    {
        "CreatedAt",
        "ModifiedAt",
        "UpdatedAt",
        "DeletedAt",
        "CreatedBy",
        "ModifiedBy",
        "UpdatedBy",
        "DeletedBy",
        "RowVersion",
        "PasswordHash",
        "SecurityStamp",
        "ConcurrencyStamp"
    };

    // Broad universal Arabic <-> English stem hints across domains (Restaurant, Clinic, ERP, Retail, HR, School, Real Estate, etc.)
    private static readonly (string[] ArabicTerms, string[] EnglishTerms)[] UniversalDomainHints =
    [
        (["مكن", "مكين", "ماكين", "ماكن", "مكائن", "مكانة", "مكانه", "آلات", "الات", "أجهزة", "جهاز", "تابلت", "لابتوب", "موبايل", "شاش", "كاميرا", "راوتر", "سيرفر"], ["machine", "device", "equipment", "tablet", "laptop", "phone", "screen", "camera", "router", "server", "hardware"]),
        (["درج", "أدراج", "ادراج", "فتحة", "فتحات", "عين", "عيون"], ["tray", "slot"]),
        (["منتج", "بضاع", "صنف", "أصناف", "اصناف", "سلع", "وجب", "أكل", "اكل", "مشروب", "منيو", "طبق", "أطباق", "خامات", "مواد", "نسخ", "إصدار", "رخص"], ["product", "item", "good", "menu", "dish", "meal", "food", "drink", "beverage", "catalog", "material", "version", "edition", "copy", "license", "software"]),
        (["مبيع", "بيع", "فاتور", "فواتير", "إيراد", "فلوس", "طلب", "طلبات", "اوردر", "أوردر", "شيك"], ["sale", "order", "invoice", "transaction", "payment", "revenue", "receipt", "bill", "check"]),
        (["ترابيز", "طاول", "حجز", "حجوز", "صالة", "ركن"], ["table", "dining", "reservation", "booking", "seat", "hall"]),
        (["مطبخ", "شيف", "تحضير", "وصف", "مكون", "إضاف"], ["kitchen", "chef", "recipe", "ingredient", "addon", "modifier", "prep"]),
        (["دكتور", "طبيب", "أطباء", "مريض", "مرضى", "كشف", "عياد", "روشت", "تحليل", "موعد", "مواعيد", "دوا", "أدوية", "ادوية"], ["doctor", "physician", "patient", "clinic", "appointment", "visit", "prescription", "medical", "lab", "medicine", "drug"]),
        (["مخزن", "مخازن", "مخزون", "مستودع", "مستودعات", "جرد", "كمي", "رصيد", "تحويل"], ["warehouse", "inventory", "stock", "store", "batch", "transfer"]),
        (["موظف", "عامل", "عمال", "مندوب", "مستخدم", "يوزر", "كاشير", "طيار", "دليفري", "سائق", "مدرس", "معلم"], ["employee", "staff", "worker", "user", "cashier", "driver", "delivery", "waiter", "member", "account", "teacher", "instructor"]),
        (["مشتريات", "مشتري", "شراء", "أمر شراء", "أوامر شراء", "اوامر شراء", "توريد"], ["purchase", "procurement"]),
        (["مورد", "موردين"], ["supplier", "vendor"]),
        (["سعر", "أسعار", "اسعار", "تكلف", "خصم", "عرض", "عروض", "كوبون"], ["price", "pricing", "cost", "rate", "discount", "offer", "promo", "coupon", "tariff"]),
        (["عميل", "عملاء", "زبون", "زباين", "ضيف", "نزيل", "طالب", "طلاب", "طلبة"], ["customer", "client", "guest", "patient", "student", "member"]),
        (["مكان", "أماكن", "اماكن", "موقع", "مواقع", "فرع", "فروع", "عنوان", "منطق", "مدين", "غرف", "قاع", "شقق", "شقة", "وحدات", "عقار"], ["location", "branch", "address", "site", "region", "city", "area", "room", "zone", "apartment", "unit", "property"]),
        (["رحل", "تعبئ", "زيار", "مهم", "صيان", "توصيل", "عربيات", "سيارات", "مركب"], ["trip", "refill", "task", "visit", "maintenance", "operation", "delivery", "vehicle", "car", "truck"]),
        (["كورس", "مادة", "مواد", "فصل", "فصول", "امتحان", "عقد", "عقود", "اشتراك", "تذكرة", "تذاكر", "شكوى", "شكاوى"], ["course", "subject", "class", "exam", "contract", "subscription", "ticket", "complaint"]),
        // NOTE: not bare "فئ" — after normalization (ئ -> ي) it becomes "في" and matched every "في / فيه / فيهم"
        (["قسم", "أقسام", "فئات", "الفئ", "تصنيف", "نوع", "حال", "مارك", "براند"], ["department", "category", "type", "group", "status", "role", "brand"])
    ];

    // How people actually say each concept (for the Whisper vocabulary hint & schema overview), keyed by the concept's first stem above
    private static readonly Dictionary<string, string> SpokenWordForConcept = new()
    {
        ["مكن"] = "الماكينات", ["درج"] = "الأدراج", ["منتج"] = "المنتجات", ["مبيع"] = "المبيعات", ["ترابيز"] = "الحجوزات",
        ["مطبخ"] = "المطبخ", ["دكتور"] = "الدكاترة والمرضى", ["مخزن"] = "المخازن", ["موظف"] = "الموظفين", ["مورد"] = "الموردين",
        ["سعر"] = "الأسعار", ["عميل"] = "العملاء", ["مكان"] = "الفروع والأماكن", ["رحل"] = "الرحلات والصيانة",
        ["كورس"] = "الكورسات والعقود", ["قسم"] = "الأقسام"
    };

    public DatabaseService(string connectionString)
    {
        if (string.IsNullOrWhiteSpace(connectionString))
            throw new ArgumentException("Connection string cannot be null or empty.", nameof(connectionString));

        _connectionString = connectionString;
    }

    public void ChangeConnectionString(string newConnectionString)
    {
        if (string.IsNullOrWhiteSpace(newConnectionString))
            throw new ArgumentException("Connection string cannot be null or empty.", nameof(newConnectionString));

        _connectionString = newConnectionString;
        ClearCache();
    }

    public void ClearCache()
    {
        _cachedSchema = null;
        _tableSchemaMap = null;
        _tableColumnsMap = null;
        _tableColumnTypesMap = null;
        _tablePrimaryKeyMap = null;
        _tableForeignKeysMap = null;
        _tableEntityValuesMap = null;
        _numericCodeMappingsMap = null;
        _formattedTableLines = null;
        _tableSampleDataMap = null;
        _allTablesDirectoryLine = null;
        _keyGraph = null;
        ResetConversationContext();
    }

    /// <summary>
    /// Forgets the relational-graph follow-up state (last target table + matched entities).
    /// </summary>
    public void ResetConversationContext()
    {
        _lastResolvedTargetTable = null;
        _lastResolvedMatchedEntities = null;
        _lastResolvedIdSubquery = null;
    }

    public string DatabaseName
    {
        get
        {
            try
            {
                var name = new SqlConnectionStringBuilder(_connectionString).InitialCatalog;
                return string.IsNullOrWhiteSpace(name) ? "البيانات" : name;
            }
            catch
            {
                return "البيانات";
            }
        }
    }

    /// <summary>Server + database name, used to keep each database's learned knowledge separate.</summary>
    public string DatabaseKey
    {
        get
        {
            try
            {
                var builder = new SqlConnectionStringBuilder(_connectionString);
                return $"{builder.DataSource}_{builder.InitialCatalog}";
            }
            catch
            {
                return DatabaseName;
            }
        }
    }

    public int TableCount => _tableSchemaMap?.Count ?? 0;

    private string ResolvePerDatabaseNotesFilePath(string? configuredNotesPath = "database-notes.txt")
    {
        var safeDbName = Regex.Replace(DatabaseName, @"[^\w\-]+", "_").Trim('_');
        if (string.IsNullOrWhiteSpace(safeDbName))
            safeDbName = "DefaultDB";

        string baseFolder = AppContext.BaseDirectory;
        var devRootCandidate = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", ".."));
        if (File.Exists(Path.Combine(devRootCandidate, "database-notes.txt")) ||
            File.Exists(Path.Combine(devRootCandidate, "agentsettings.json")))
        {
            baseFolder = devRootCandidate;
        }
        else if (!string.IsNullOrWhiteSpace(configuredNotesPath) && Path.IsPathRooted(configuredNotesPath))
        {
            baseFolder = Path.GetDirectoryName(configuredNotesPath) ?? baseFolder;
        }

        return Path.Combine(baseFolder, $"database-notes-{safeDbName}.txt");
    }

    // Matches lines like: [Sales].[Sales].[Status]: 1 = عملية ناجحة / تمت | 2 = عملية فاشلة / فشلت
    private static readonly Regex CodeMappingLinePattern = new(
        @"^\s*(?:\[(?<schema>\w+)\]\.)?\[(?<table>\w+)\]\.\[(?<col>\w+)\]\s*:\s*(?<pairs>.+)$",
        RegexOptions.Compiled | RegexOptions.IgnoreCase);

    /// <summary>
    /// Reads any user-edited "[Schema].[Table].[Column]: 1 = ... | 2 = ..." code mappings from the per-database file.
    /// </summary>
    public void ReloadCodeMappingsFromFile(string? configuredNotesPath = "database-notes.txt")
    {
        var path = ResolvePerDatabaseNotesFilePath(configuredNotesPath);
        if (!File.Exists(path))
            return;

        _numericCodeMappingsMap ??= new Dictionary<string, Dictionary<string, string>>(StringComparer.OrdinalIgnoreCase);
        try
        {
            foreach (var rawLine in File.ReadAllLines(path))
            {
                var line = rawLine.Trim();
                if (line.Length == 0 || line.StartsWith('#'))
                    continue;

                var m = CodeMappingLinePattern.Match(line);
                if (!m.Success)
                    continue;

                var key = $"{m.Groups["table"].Value}.{m.Groups["col"].Value}";
                var map = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
                foreach (var part in m.Groups["pairs"].Value.Split('|', StringSplitOptions.RemoveEmptyEntries))
                {
                    var eqIdx = part.IndexOf('=');
                    if (eqIdx <= 0)
                        continue;
                    var code = part[..eqIdx].Trim();
                    var meaning = part[(eqIdx + 1)..].Trim();
                    if (code.Length > 0 && meaning.Length > 0)
                        map[code] = meaning;
                }

                if (map.Count > 0)
                    _numericCodeMappingsMap[key] = map;
            }
        }
        catch
        {
        }
    }

    /// <summary>
    /// Automatically generates (if not already present) or updates the per-database dictionary &amp; status-codes file
    /// (e.g. "database-notes-MyDatabase.txt") containing:
    ///   1. Every numeric Status / Type / Method / Priority column discovered in the database and what each number (1, 2, 4...) means.
    ///   2. Custom notes and a complete commented directory of all tables, columns, decoded abbreviations, and sample values.
    /// </summary>
    public string EnsureDatabaseNotesDictionaryFile(string? configuredNotesPath = "database-notes.txt")
    {
        var perDbNotesPath = ResolvePerDatabaseNotesFilePath(configuredNotesPath);
        var baseFolder = Path.GetDirectoryName(perDbNotesPath) ?? AppContext.BaseDirectory;
        var safeDbName = Regex.Replace(DatabaseName, @"[^\w\-]+", "_").Trim('_');

        if (File.Exists(perDbNotesPath))
        {
            ReloadCodeMappingsFromFile(configuredNotesPath);
            // If an older notes file existed before numeric status codes were added, prepend the discovered codes section once
            try
            {
                var existingText = File.ReadAllText(perDbNotesPath, Encoding.UTF8);
                if (_numericCodeMappingsMap is { Count: > 0 } && _tableSchemaMap != null &&
                    !existingText.Contains("أكواد الحالات والأنواع الرقمية", StringComparison.Ordinal))
                {
                    var codeSection = new StringBuilder();
                    codeSection.AppendLine("# === 🔢 أكواد الحالات والأنواع الرقمية المكتشفة في الجداول (عدّل المعنى لو مختلف عندك) ===");
                    foreach (var (tableCol, map) in _numericCodeMappingsMap.OrderBy(k => k.Key))
                    {
                        var parts = tableCol.Split('.');
                        if (parts.Length != 2) continue;
                        var schema = _tableSchemaMap.GetValueOrDefault(parts[0], "dbo");
                        var pairsText = string.Join(" | ", map.Select(kv => $"{kv.Key} = {kv.Value}"));
                        codeSection.AppendLine($"[{schema}].[{parts[0]}].[{parts[1]}]: {pairsText}");
                    }
                    codeSection.AppendLine();
                    File.WriteAllText(perDbNotesPath, codeSection + existingText, Encoding.UTF8);
                }
            }
            catch { }
            return perDbNotesPath;
        }

        try
        {
            var sb = new StringBuilder();
            sb.AppendLine($"# ==============================================================================");
            sb.AppendLine($"# قاموس وأكواد قاعدة البيانات: {DatabaseName}");
            sb.AppendLine($"# ==============================================================================");
            sb.AppendLine("# الملف ده بيتولد تلقائياً أول ما البرنامج يتوصل بالداتا بيز (Connection String).");
            sb.AppendLine("# فايدته: بيعرّف المساعد الصوتي معنى كل رقم جوه أعمدة الـ Status و Type و Method و Priority");
            sb.AppendLine("# عشان يفهم رقم 1 أو 2 أو 4 معناه إيه في كل جدول، وتقدر تعدل أي معنى بعد علامة (=) وتحفظ الملف!");
            sb.AppendLine("# ==============================================================================");
            sb.AppendLine();

            if (_numericCodeMappingsMap is { Count: > 0 } && _tableSchemaMap != null)
            {
                sb.AppendLine("# === 🔢 أكواد الحالات والأنواع الرقمية المكتشفة في الجداول (عدّل المعنى لو مختلف عندك) ===");
                foreach (var (tableCol, map) in _numericCodeMappingsMap.OrderBy(k => k.Key))
                {
                    var parts = tableCol.Split('.');
                    if (parts.Length != 2) continue;
                    var schema = _tableSchemaMap.GetValueOrDefault(parts[0], "dbo");
                    var pairsText = string.Join(" | ", map.Select(kv => $"{kv.Key} = {kv.Value}"));
                    sb.AppendLine($"[{schema}].[{parts[0]}].[{parts[1]}]: {pairsText}");
                }
                sb.AppendLine();
            }

            // Copy initial notes from default database-notes.txt if this is VendingMachineDB
            var defaultNotesFile = Path.Combine(baseFolder, "database-notes.txt");
            if (safeDbName.Equals("VendingMachineDB", StringComparison.OrdinalIgnoreCase) && File.Exists(defaultNotesFile))
            {
                sb.AppendLine("# === 📌 ملاحظات العلاقات والجداول ===");
                foreach (var line in File.ReadAllLines(defaultNotesFile))
                {
                    var trimmed = line.Trim();
                    if (trimmed.Length > 0 && !trimmed.StartsWith('#'))
                        sb.AppendLine(trimmed);
                }
                sb.AppendLine();
            }

            if (_formattedTableLines is { Count: > 0 })
            {
                sb.AppendLine($"# === دليل الجداول والأعمدة المكتشفة تلقائياً في ({DatabaseName}) ({_formattedTableLines.Count} جدول) ===");
                foreach (var tableLine in _formattedTableLines.Values)
                {
                    sb.AppendLine("# " + tableLine);
                }
            }

            File.WriteAllText(perDbNotesPath, sb.ToString(), Encoding.UTF8);
            Console.WriteLine($"[DB Dictionary] 📝 تم توليد ملف أكواد وقاموس الداتا بيز تلقائياً: {perDbNotesPath}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[DB Dictionary Warning] تعذر إنشاء ملف القاموس: {ex.Message}");
        }

        return perDbNotesPath;
    }

    /// <summary>
    /// Returns Arabic concept words for the tables that exist in THIS database (e.g. Machines -> "مكن"),
    /// used to bias Whisper towards this database's topics.
    /// NOTE: real entity names (people, branches...) are deliberately NOT included — Whisper tends to
    /// repeat prompt names endlessly on noise/silence ("كريم حسن، كريم حسن، ...").
    /// </summary>
    public IReadOnlyList<string> GetVocabularyTerms(int maxTerms = 20)
    {
        var terms = new List<string>();
        if (_tableSchemaMap == null)
            return terms;

        foreach (var (arabicTerms, englishTerms) in UniversalDomainHints)
        {
            if (_tableSchemaMap.Keys.Any(t => englishTerms.Any(en => t.Contains(en, StringComparison.OrdinalIgnoreCase))))
            {
                // Whisper needs real spoken words ("ماكينة"), not matching stems ("مكن") — stems pulled it towards
                // wrong words (e.g. "مكينة" heard as "مكان")
                terms.Add(SpokenWordForConcept.GetValueOrDefault(arabicTerms[0], arabicTerms[0]));
            }
        }

        return terms
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .Take(maxTerms)
            .ToList();
    }

    public async Task<string> GetDatabaseSchemaAsync()
    {
        if (!string.IsNullOrEmpty(_cachedSchema))
            return _cachedSchema;

        // Startup preload and the first question can race; only load the schema once
        await _schemaLoadLock.WaitAsync();
        try
        {
            if (!string.IsNullOrEmpty(_cachedSchema))
                return _cachedSchema;

            return await LoadDatabaseSchemaAsync();
        }
        finally
        {
            _schemaLoadLock.Release();
        }
    }

    private async Task<string> LoadDatabaseSchemaAsync()
    {
        const string schemaQuery = @"
            SELECT 
                c.TABLE_SCHEMA AS TableSchema,
                c.TABLE_NAME AS TableName,
                c.COLUMN_NAME AS ColumnName,
                c.DATA_TYPE AS DataType,
                CASE WHEN pk.COLUMN_NAME IS NOT NULL THEN 1 ELSE 0 END AS IsPrimaryKey,
                CAST(ep.value AS nvarchar(200)) AS Description
            FROM INFORMATION_SCHEMA.COLUMNS c
            LEFT JOIN (
                SELECT ku.TABLE_SCHEMA, ku.TABLE_NAME, ku.COLUMN_NAME
                FROM INFORMATION_SCHEMA.TABLE_CONSTRAINTS tc
                INNER JOIN INFORMATION_SCHEMA.KEY_COLUMN_USAGE ku
                    ON tc.CONSTRAINT_NAME = ku.CONSTRAINT_NAME
                   AND tc.TABLE_SCHEMA = ku.TABLE_SCHEMA
                   AND tc.TABLE_NAME = ku.TABLE_NAME
                WHERE tc.CONSTRAINT_TYPE = 'PRIMARY KEY'
            ) pk
                ON c.TABLE_SCHEMA = pk.TABLE_SCHEMA
               AND c.TABLE_NAME = pk.TABLE_NAME
               AND c.COLUMN_NAME = pk.COLUMN_NAME
            LEFT JOIN sys.extended_properties ep
                ON ep.major_id = OBJECT_ID(QUOTENAME(c.TABLE_SCHEMA) + '.' + QUOTENAME(c.TABLE_NAME))
               AND ep.minor_id = COLUMNPROPERTY(OBJECT_ID(QUOTENAME(c.TABLE_SCHEMA) + '.' + QUOTENAME(c.TABLE_NAME)), c.COLUMN_NAME, 'ColumnId')
               AND ep.name = 'MS_Description'
            ORDER BY c.TABLE_SCHEMA, c.TABLE_NAME, c.ORDINAL_POSITION;";

        const string fkQuery = @"
            SELECT 
                OBJECT_SCHEMA_NAME(fk.parent_object_id) AS ParentSchema,
                OBJECT_NAME(fk.parent_object_id) AS ParentTable,
                c1.name AS ParentColumn,
                OBJECT_SCHEMA_NAME(fk.referenced_object_id) AS ReferencedSchema,
                OBJECT_NAME(fk.referenced_object_id) AS ReferencedTable,
                c2.name AS ReferencedColumn
            FROM sys.foreign_key_columns fkc
            INNER JOIN sys.foreign_keys fk ON fkc.constraint_object_id = fk.object_id
            INNER JOIN sys.columns c1 ON fkc.parent_object_id = c1.object_id AND fkc.parent_column_id = c1.column_id
            INNER JOIN sys.columns c2 ON fkc.referenced_object_id = c2.object_id AND fkc.referenced_column_id = c2.column_id;";

        try
        {
            await using var connection = new SqlConnection(_connectionString);
            await connection.OpenAsync();

            var allColumns = (await connection.QueryAsync<SchemaColumnInfo>(schemaQuery))
                .Where(c => !SystemTablesToIgnore.Contains(c.TableName) &&
                            !NoiseColumnsToIgnore.Contains(c.ColumnName))
                .ToList();

            var allForeignKeys = (await connection.QueryAsync<ForeignKeyInfo>(fkQuery)).ToList();
            _tableForeignKeysMap = allForeignKeys
                .GroupBy(f => f.ParentTable, StringComparer.OrdinalIgnoreCase)
                .ToDictionary(
                    g => g.Key,
                    g => g.ToList(),
                    StringComparer.OrdinalIgnoreCase);

            _tableSchemaMap = allColumns
                .GroupBy(c => c.TableName, StringComparer.OrdinalIgnoreCase)
                .ToDictionary(
                    g => g.Key,
                    g => g.First().TableSchema,
                    StringComparer.OrdinalIgnoreCase);

            _tableColumnsMap = allColumns
                .GroupBy(c => c.TableName, StringComparer.OrdinalIgnoreCase)
                .ToDictionary(
                    g => g.Key,
                    g => new HashSet<string>(g.Select(c => c.ColumnName), StringComparer.OrdinalIgnoreCase),
                    StringComparer.OrdinalIgnoreCase);

            _tableColumnTypesMap = allColumns
                .GroupBy(c => c.TableName, StringComparer.OrdinalIgnoreCase)
                .ToDictionary(
                    g => g.Key,
                    g => g.GroupBy(c => c.ColumnName, StringComparer.OrdinalIgnoreCase)
                          .ToDictionary(cg => cg.Key, cg => ToCompactType(cg.First().DataType), StringComparer.OrdinalIgnoreCase),
                    StringComparer.OrdinalIgnoreCase);

            _tablePrimaryKeyMap = allColumns
                .Where(c => c.IsPrimaryKey)
                .GroupBy(c => c.TableName, StringComparer.OrdinalIgnoreCase)
                .ToDictionary(
                    g => g.Key,
                    g => g.First().ColumnName,
                    StringComparer.OrdinalIgnoreCase);

            _formattedTableLines = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            _tableSampleDataMap = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            _tableEntityValuesMap = new Dictionary<string, List<EntityValueItem>>(StringComparer.OrdinalIgnoreCase);
            _numericCodeMappingsMap = new Dictionary<string, Dictionary<string, string>>(StringComparer.OrdinalIgnoreCase);

            // Load any user-customized numeric status/type mappings from database-notes-<DB>.txt first
            ReloadCodeMappingsFromFile();

            var groupedTables = allColumns.GroupBy(c => c.TableName, StringComparer.OrdinalIgnoreCase).ToList();
            var allTableNamesList = new List<string>(groupedTables.Count);
            var sb = new StringBuilder();

            foreach (var table in groupedTables)
            {
                var first = table.First();
                var fullTableName = $"[{first.TableSchema}].[{first.TableName}]";
                allTableNamesList.Add(fullTableName);

                _tableForeignKeysMap.TryGetValue(first.TableName, out var tableFks);

                // Discover numeric Status / Type / Method / Priority codes in this table and infer their meanings if not already defined
                await DiscoverNumericCodeColumnsAsync(connection, first.TableSchema, first.TableName, table, tableFks);

                // Compact column format: every token here is re-read by the LLM on every question,
                // and prompt reading is ~85% of the response time on CPU-only devices.
                // If a column has an abbreviated/cryptic name (e.g. Trx_Amt, Cust_Bal), numeric status codes, or a SQL MS_Description comment,
                // attach its decoded meaning so the LLM understands any database schema automatically.
                var lowCardHints = await TryLoadLowCardinalityColumnHintsAsync(connection, first.TableSchema, first.TableName, table);
                var cols = table.Select(c =>
                {
                    if (c.IsPrimaryKey)
                        return $"{c.ColumnName}(PK)";

                    var fk = tableFks?.FirstOrDefault(f => f.ParentColumn.Equals(c.ColumnName, StringComparison.OrdinalIgnoreCase));
                    if (fk != null)
                    {
                        var referencesPk = _tablePrimaryKeyMap.TryGetValue(fk.ReferencedTable, out var refPk) &&
                                           refPk.Equals(fk.ReferencedColumn, StringComparison.OrdinalIgnoreCase);
                        return referencesPk
                            ? $"{c.ColumnName}(FK->[{fk.ReferencedSchema}].[{fk.ReferencedTable}])"
                            : $"{c.ColumnName}(FK->[{fk.ReferencedSchema}].[{fk.ReferencedTable}].{fk.ReferencedColumn})";
                    }

                    var shortType = ToCompactType(c.DataType);
                    string? codeHint = null;
                    if (_numericCodeMappingsMap.TryGetValue($"{first.TableName}.{c.ColumnName}", out var codeMap) && codeMap.Count > 0)
                    {
                        codeHint = string.Join(", ", codeMap.Select(kv => $"{kv.Key}={kv.Value}"));
                    }

                    var semanticHint = BuildColumnSemanticHint(c.ColumnName, c.Description, codeHint ?? lowCardHints.GetValueOrDefault(c.ColumnName));
                    if (semanticHint.Length > 0)
                    {
                        return shortType.Length == 0
                            ? $"{c.ColumnName}({semanticHint})"
                            : $"{c.ColumnName}({shortType}:{semanticHint})";
                    }

                    return shortType.Length == 0 ? c.ColumnName : $"{c.ColumnName}({shortType})";
                });

                // Automatically index entity values (Id + Name) from any Name/Title column so the DB teaches the AI its own vocabulary & values
                var pkCol = _tablePrimaryKeyMap.TryGetValue(first.TableName, out var pk) ? pk : null;
                var entityValues = await TryLoadTableEntityValuesAsync(connection, first.TableSchema, first.TableName, pkCol, table);
                if (entityValues.Count > 0)
                {
                    _tableEntityValuesMap[first.TableName] = entityValues;
                    var topSamples = entityValues
                        .Take(2)
                        .Select(v => v.Name.Length > 25 ? v.Name[..25] : v.Name);
                    var sampleText = string.Join(" | ", topSamples);
                    _tableSampleDataMap[first.TableName] = sampleText;

                    var line = $"{fullTableName}: {string.Join(", ", cols)} -- Examples: {sampleText}";
                    _formattedTableLines[first.TableName] = line;
                    sb.AppendLine(line);
                }
                else
                {
                    var line = $"{fullTableName}: {string.Join(", ", cols)}";
                    _formattedTableLines[first.TableName] = line;
                    sb.AppendLine(line);
                }
            }

            _allTablesDirectoryLine = "All Tables in Database: " + string.Join(", ", allTableNamesList);
            _cachedSchema = sb.ToString().Trim();
            Console.WriteLine($"[DB Schema Loaded] {_tableSchemaMap.Count} tables, {allForeignKeys.Count} foreign keys & {_tableEntityValuesMap.Values.Sum(v => v.Count)} entity values indexed dynamically.");
            return _cachedSchema;
        }
        catch (SqlException ex)
        {
            throw new InvalidOperationException($"Database error while retrieving schema: {ex.Message}", ex);
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Unexpected error while retrieving database schema: {ex.Message}", ex);
        }
    }

    private static async Task<List<EntityValueItem>> TryLoadTableEntityValuesAsync(
        SqlConnection connection,
        string schemaName,
        string tableName,
        string? pkColumnName,
        IEnumerable<SchemaColumnInfo> columns)
    {
        // Index ALL name-like text columns (e.g. English "Name" AND "ArabicName" / "NameAr" / "Title"),
        // so a product stored as Name="Red Bull 250ml", ArabicName="ريد بول" is found by its Arabic name too.
        var nameColumns = columns
            .Where(c =>
                (c.DataType.Contains("char", StringComparison.OrdinalIgnoreCase) ||
                 c.DataType.Contains("text", StringComparison.OrdinalIgnoreCase)) &&
                (c.ColumnName.Equals("Name", StringComparison.OrdinalIgnoreCase) ||
                 c.ColumnName.Equals("Title", StringComparison.OrdinalIgnoreCase) ||
                 c.ColumnName.EndsWith("Name", StringComparison.OrdinalIgnoreCase) ||
                 c.ColumnName.Contains("NameAr", StringComparison.OrdinalIgnoreCase) ||
                 c.ColumnName.Contains("Name_Ar", StringComparison.OrdinalIgnoreCase) ||
                 c.ColumnName.Contains("TitleAr", StringComparison.OrdinalIgnoreCase)))
            .OrderBy(c => c.ColumnName.Equals("Name", StringComparison.OrdinalIgnoreCase) ? 0 : 1)
            .Take(3)
            .ToList();

        if (nameColumns.Count == 0)
            return [];

        var idExpr = !string.IsNullOrWhiteSpace(pkColumnName)
            ? $"CAST([{pkColumnName}] AS nvarchar(64))"
            : "CAST('' AS nvarchar(64))";

        var result = new List<EntityValueItem>();
        foreach (var nameCol in nameColumns)
        {
            try
            {
                var sql = $"SELECT TOP 250 {idExpr} AS Id, CAST([{nameCol.ColumnName}] AS nvarchar(200)) AS Name FROM [{schemaName}].[{tableName}] WHERE [{nameCol.ColumnName}] IS NOT NULL";
                var rows = await connection.QueryAsync<(string Id, string Name)>(sql);

                result.AddRange(rows
                    .Where(r => !string.IsNullOrWhiteSpace(r.Name))
                    .Select(r => new EntityValueItem(
                        r.Id?.Trim() ?? string.Empty,
                        r.Name.Trim(),
                        NormalizeArabicText(r.Name),
                        nameCol.ColumnName)));
            }
            catch
            {
                // Ignore a column that can't be read; keep the others
            }
        }

        return result;
    }

    // Universal enterprise SQL abbreviation dictionary (handles cryptic ERP/legacy column & table names like Trx_Amt, Cust_Bal, Inv_Dt, Prd_Unt_Prc)
    private static readonly Dictionary<string, string> SqlAbbreviationMap = new(StringComparer.OrdinalIgnoreCase)
    {
        ["trx"] = "Transaction", ["txn"] = "Transaction", ["trans"] = "Transaction",
        ["amt"] = "Amount", ["amnt"] = "Amount",
        ["qty"] = "Quantity", ["qnty"] = "Quantity",
        ["prc"] = "Price", ["up"] = "UnitPrice", ["unt"] = "Unit",
        ["dt"] = "Date", ["tm"] = "Time", ["dttm"] = "DateTime",
        ["cust"] = "Customer", ["cstmr"] = "Customer", ["clnt"] = "Client",
        ["emp"] = "Employee", ["stf"] = "Staff", ["wrk"] = "Worker",
        ["sal"] = "Salary", ["wg"] = "Wage",
        ["bal"] = "Balance", ["acc"] = "Account", ["acct"] = "Account",
        ["inv"] = "Invoice", ["ord"] = "Order", ["po"] = "PurchaseOrder", ["so"] = "SalesOrder",
        ["prd"] = "Product", ["prod"] = "Product", ["itm"] = "Item", ["art"] = "Article",
        ["cat"] = "Category", ["ctg"] = "Category", ["grp"] = "Group",
        ["dept"] = "Department", ["dpt"] = "Department", ["div"] = "Division",
        ["br"] = "Branch", ["brn"] = "Branch", ["brch"] = "Branch",
        ["wh"] = "Warehouse", ["whs"] = "Warehouse", ["wrhs"] = "Warehouse", ["str"] = "Store", ["stk"] = "Stock",
        ["loc"] = "Location", ["addr"] = "Address", ["rgn"] = "Region",
        ["sup"] = "Supplier", ["supp"] = "Supplier", ["vnd"] = "Vendor",
        ["sts"] = "Status", ["stat"] = "Status", ["st"] = "State", ["flg"] = "Flag",
        ["actv"] = "Active", ["del"] = "Deleted", ["cncl"] = "Cancelled",
        ["tot"] = "Total", ["ttl"] = "Total", ["subtot"] = "Subtotal",
        ["dsc"] = "Discount", ["disc"] = "Discount", ["pct"] = "Percent",
        ["vat"] = "Tax", ["tx"] = "Tax",
        ["doc"] = "Document", ["dr"] = "Doctor", ["phys"] = "Physician",
        ["pat"] = "Patient", ["appt"] = "Appointment", ["clnc"] = "Clinic", ["rx"] = "Prescription",
        ["std"] = "Student", ["crs"] = "Course", ["subj"] = "Subject", ["cls"] = "Class",
        ["veh"] = "Vehicle", ["pkg"] = "Package", ["shp"] = "Shipment", ["dlv"] = "Delivery",
        ["pay"] = "Payment", ["pmt"] = "Payment", ["mthd"] = "Method", ["curr"] = "Currency",
        ["ref"] = "Reference", ["nm"] = "Name", ["fnm"] = "FirstName", ["lnm"] = "LastName",
        ["cd"] = "Code", ["desc"] = "Description", ["dscr"] = "Description", ["rmk"] = "Remarks",
        ["tel"] = "Phone", ["ph"] = "Phone", ["mob"] = "Mobile",
        ["usr"] = "User", ["mgr"] = "Manager", ["rep"] = "Representative",
        ["hdr"] = "Header", ["dtl"] = "Details", ["hist"] = "History", ["cfg"] = "Config",
        ["maint"] = "Maintenance", ["rcpt"] = "Receipt", ["ret"] = "Return", ["xfer"] = "Transfer",
        ["mch"] = "Machine", ["mach"] = "Machine", ["eqp"] = "Equipment", ["dev"] = "Device",
        ["sls"] = "Sales", ["pur"] = "Purchase", ["purch"] = "Purchase",
        ["exp"] = "Expense", ["rev"] = "Revenue", ["prf"] = "Profit", ["cst"] = "Cost", ["val"] = "Value"
    };

    /// <summary>
    /// Expands abbreviated SQL identifiers (e.g. "Trx_Amt" -> "TransactionAmount", "CUST_BAL" -> "CustomerBalance", "PrdUntPrc" -> "ProductUnitPrice").
    /// Returns the original identifier if no abbreviation tokens were present.
    /// </summary>
    public static string ExpandIdentifierAbbreviations(string identifier)
    {
        if (string.IsNullOrWhiteSpace(identifier))
            return string.Empty;

        // Split by underscore or CamelCase boundary
        var rawTokens = Regex.Replace(identifier, @"([a-z0-9])([A-Z])", "$1_$2")
            .Split(['_', '-', ' '], StringSplitOptions.RemoveEmptyEntries);

        if (rawTokens.Length == 0)
            return identifier;

        bool changed = false;
        var expanded = new List<string>(rawTokens.Length);
        foreach (var token in rawTokens)
        {
            if (SqlAbbreviationMap.TryGetValue(token, out var fullWord))
            {
                expanded.Add(fullWord);
                changed = true;
            }
            else
            {
                expanded.Add(token);
            }
        }

        return changed ? string.Concat(expanded) : identifier;
    }

    private static string BuildColumnSemanticHint(string columnName, string? msDescription, string? sampleCategories)
    {
        var parts = new List<string>();
        if (!string.IsNullOrWhiteSpace(msDescription))
        {
            var cleanDesc = msDescription.Trim().Replace("\r", " ").Replace("\n", " ");
            if (cleanDesc.Length > 40) cleanDesc = cleanDesc[..40];
            parts.Add(cleanDesc);
        }
        else
        {
            var expanded = ExpandIdentifierAbbreviations(columnName);
            if (!string.Equals(expanded, columnName, StringComparison.OrdinalIgnoreCase))
            {
                parts.Add($"={expanded}");
            }
        }

        if (!string.IsNullOrWhiteSpace(sampleCategories))
        {
            parts.Add(sampleCategories);
        }

        return string.Join(" ", parts);
    }

    /// <summary>
    /// Samples distinct values from low-cardinality categorical/status/type text columns (e.g. Status, OrderType, PaymentMethod, Sts_Cd)
    /// so the LLM knows the exact filter values used inside THIS database.
    /// </summary>
    private static async Task<Dictionary<string, string>> TryLoadLowCardinalityColumnHintsAsync(
        SqlConnection connection,
        string schemaName,
        string tableName,
        IEnumerable<SchemaColumnInfo> columns)
    {
        var hints = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        var candidateCols = columns
            .Where(c => !c.IsPrimaryKey &&
                        (c.DataType.Contains("char", StringComparison.OrdinalIgnoreCase) ||
                         c.DataType.Contains("text", StringComparison.OrdinalIgnoreCase)))
            .Where(c =>
            {
                var exp = ExpandIdentifierAbbreviations(c.ColumnName);
                return Regex.IsMatch(exp, @"(?:Status|State|Type|Method|Category|Gender|Role|Stage|Priority|Currency|Mode)", RegexOptions.IgnoreCase);
            })
            .Take(2)
            .ToList();

        foreach (var col in candidateCols)
        {
            try
            {
                var sql = $"SELECT DISTINCT TOP 6 CAST([{col.ColumnName}] AS nvarchar(40)) FROM [{schemaName}].[{tableName}] WHERE [{col.ColumnName}] IS NOT NULL";
                var vals = (await connection.QueryAsync<string>(sql))
                    .Select(v => v?.Trim())
                    .Where(v => !string.IsNullOrWhiteSpace(v) && v!.Length <= 25)
                    .ToList();

                if (vals.Count is >= 1 and <= 5)
                {
                    hints[col.ColumnName] = "vals:" + string.Join("|", vals);
                }
            }
            catch
            {
            }
        }

        return hints;
    }

    /// <summary>
    /// Automatically discovers integer Status / Type / Method / Priority columns across any connected database,
    /// queries their distinct numbers (1, 2, 3, 4...), and infers their initial Arabic meanings from companion
    /// timestamp/reason columns (PaidAt, FailedAt, ReceivedAt, CancelledAt...) if not already defined in the notes file.
    /// </summary>
    private async Task DiscoverNumericCodeColumnsAsync(
        SqlConnection connection,
        string schemaName,
        string tableName,
        IEnumerable<SchemaColumnInfo> columns,
        List<ForeignKeyInfo>? tableFks)
    {
        if (_numericCodeMappingsMap == null)
            return;

        var colList = columns.ToList();
        var colNames = colList.Select(c => c.ColumnName).ToHashSet(StringComparer.OrdinalIgnoreCase);

        var numericCodeCols = colList
            .Where(c => !c.IsPrimaryKey &&
                        !c.ColumnName.EndsWith("Id", StringComparison.OrdinalIgnoreCase) &&
                        ToCompactType(c.DataType) == "int" &&
                        (tableFks == null || !tableFks.Any(f => f.ParentColumn.Equals(c.ColumnName, StringComparison.OrdinalIgnoreCase))))
            .Where(c =>
            {
                var exp = ExpandIdentifierAbbreviations(c.ColumnName);
                return Regex.IsMatch(exp, @"(?:Status|State|Type|Method|Priority|Role|Stage|Kind|Mode|LocationType)", RegexOptions.IgnoreCase);
            })
            .Take(3)
            .ToList();

        if (numericCodeCols.Count == 0)
            return;

        bool hasPaidAt = colNames.Contains("PaidAt");
        bool hasFailedAt = colNames.Contains("FailedAt");
        bool hasReceivedAt = colNames.Contains("ReceivedAt");
        bool hasCancelledAt = colNames.Contains("CancelledAt") || colNames.Contains("CanceledAt");
        bool hasCompletedAt = colNames.Contains("CompletedAt");

        foreach (var col in numericCodeCols)
        {
            var mapKey = $"{tableName}.{col.ColumnName}";
            if (_numericCodeMappingsMap.TryGetValue(mapKey, out var existingMap) && existingMap.Count > 0)
                continue; // Already loaded from the user's database-notes-<DB>.txt file

            try
            {
                var selectExtras = new List<string>();
                if (hasPaidAt) selectExtras.Add("COUNT([PaidAt]) AS PaidCnt");
                if (hasFailedAt) selectExtras.Add("COUNT([FailedAt]) AS FailedCnt");
                if (hasReceivedAt) selectExtras.Add("COUNT([ReceivedAt]) AS ReceivedCnt");
                if (hasCancelledAt)
                {
                    var cCol = colNames.Contains("CancelledAt") ? "CancelledAt" : "CanceledAt";
                    selectExtras.Add($"COUNT([{cCol}]) AS CancelledCnt");
                }
                if (hasCompletedAt) selectExtras.Add("COUNT([CompletedAt]) AS CompletedCnt");

                var extraSql = selectExtras.Count > 0 ? ", " + string.Join(", ", selectExtras) : "";
                var sql = $"SELECT TOP 8 CAST([{col.ColumnName}] AS nvarchar(20)) AS CodeVal, COUNT(*) AS TotalCnt{extraSql} " +
                          $"FROM [{schemaName}].[{tableName}] WHERE [{col.ColumnName}] IS NOT NULL GROUP BY [{col.ColumnName}] ORDER BY [{col.ColumnName}]";

                var rows = (await connection.QueryAsync(sql)).ToList();
                if (rows.Count == 0)
                    continue;

                var discovered = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
                var allCodes = rows.Select(r => (string)((IDictionary<string, object>)r)["CodeVal"]).ToList();
                string maxCode = allCodes[^1];

                foreach (IDictionary<string, object> row in rows)
                {
                    var code = row["CodeVal"]?.ToString()?.Trim() ?? "";
                    if (code.Length == 0) continue;

                    int paidCnt = row.TryGetValue("PaidCnt", out var p) ? Convert.ToInt32(p) : 0;
                    int failedCnt = row.TryGetValue("FailedCnt", out var f) ? Convert.ToInt32(f) : 0;
                    int receivedCnt = row.TryGetValue("ReceivedCnt", out var rc) ? Convert.ToInt32(rc) : 0;
                    int cancelledCnt = row.TryGetValue("CancelledCnt", out var cn) ? Convert.ToInt32(cn) : 0;
                    int completedCnt = row.TryGetValue("CompletedCnt", out var cm) ? Convert.ToInt32(cm) : 0;

                    string meaning;
                    if (failedCnt > 0 && paidCnt == 0)
                        meaning = "عملية فاشلة / فشلت";
                    else if (cancelledCnt > 0)
                        meaning = "ملغية / ملغي";
                    else if (paidCnt > 0 && failedCnt == 0)
                        meaning = "عملية ناجحة / مدفوعة / تمت";
                    else if (completedCnt > 0)
                        meaning = "مكتمل / تمت";
                    else if (hasReceivedAt)
                    {
                        meaning = receivedCnt == 0
                            ? "جديد / قيد الانتظار (لم يستلم)"
                            : (code == maxCode && allCodes.Count > 1 ? "مستلم بالكامل / مكتمل" : "مستلم جزئياً");
                    }
                    else
                    {
                        meaning = InferDefaultNumericCodeMeaning(tableName, col.ColumnName, code, maxCode);
                    }

                    discovered[code] = meaning;
                }

                if (discovered.Count > 0)
                    _numericCodeMappingsMap[mapKey] = discovered;
            }
            catch
            {
            }
        }
    }

    private static string InferDefaultNumericCodeMeaning(string tableName, string columnName, string code, string maxCode)
    {
        if (columnName.Equals("LocationType", StringComparison.OrdinalIgnoreCase))
        {
            return code switch
            {
                "1" => "مخزن / مستودع",
                "2" => "فرع / موقع",
                "3" => "ماكينة",
                _ => $"نوع موقع {code}"
            };
        }

        if (columnName.Contains("Priority", StringComparison.OrdinalIgnoreCase))
        {
            return code switch
            {
                "1" => "عالية / عاجل",
                "2" => "متوسطة / عادية",
                "3" => "منخفضة",
                _ => $"أولوية {code}"
            };
        }

        if (tableName.Contains("Machine", StringComparison.OrdinalIgnoreCase))
        {
            return code switch
            {
                "1" => "شغالة / نشطة",
                "2" => "متوقفة / صيانة",
                _ => $"حالة {code}"
            };
        }

        return code switch
        {
            "1" => "جديد / قيد التنفيذ",
            "2" when maxCode == "2" => "مكتمل / تم",
            "2" => "قيد المعالجة",
            "3" => "جزئي / مرحلة متقدمة",
            "4" => "مكتمل / تم بالكامل",
            "5" => "ملغي / مغلق",
            _ => $"كود {code}"
        };
    }

    private static string NormalizeArabicText(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return string.Empty;

        var sb = new StringBuilder(text.Length);
        foreach (char c in text)
        {
            char norm = c switch
            {
                'أ' or 'إ' or 'آ' or 'ٱ' => 'ا',
                'ة' => 'ه',
                'ى' => 'ي',
                'ؤ' => 'و',
                'ئ' => 'ي',
                _ => char.ToLowerInvariant(c)
            };

            // Skip Arabic diacritics (tashkeel) and tatweel
            if (norm is >= '\u064B' and <= '\u065F' or '\u0640')
                continue;

            sb.Append(norm);
        }

        return Regex.Replace(sb.ToString(), @"\s+", " ").Trim();
    }

    /// <summary>
    /// Universal Relational Graph SQL Resolver (0-1 ms, 100% database-agnostic):
    /// Resolves counts and entity-filtered lookups across ANY relational database using discovered
    /// Primary Keys, Foreign Keys (sys.foreign_key_columns), Bridge Tables, and Entity Values.
    /// Returns null when the question requires custom analytical SQL so Ollama handles it.
    /// </summary>
    public async Task<string?> TryResolveSqlFromRelationalGraphAsync(string userQuestion, bool hasConversationHistory = false)
    {
        await GetDatabaseSchemaAsync();
        if (_tableSchemaMap == null || _tableColumnsMap == null)
            return null;

        // If the question contains complex analytical/date/math terms, let the LLM handle it
        if (Regex.IsMatch(userQuestion, @"\b(أكبر|اكبر|أقل|اقل|أغلى|اغلى|أرخص|ارخص|مجموع|إجمالي|اجمالي|متوسط|تاريخ|يوم|شهر|سنة|بين)\b", RegexOptions.IgnoreCase))
        {
            return null;
        }

        // Per-group questions ("كام منتج في كل فئة؟", "لكل فرع", "حسب القسم") need GROUP BY — let the LLM handle them
        if (Regex.IsMatch(userQuestion, @"(?:في|ب)\s*كل\s|\bلكل\s|\bحسب\s", RegexOptions.IgnoreCase))
        {
            return null;
        }

        // CASE P: Price of one specific record (e.g. "سعر ريد بول كام؟", "البيبسي بكام؟", "طب وسعره كام؟")
        var priceSql = TryResolvePriceOfEntity(userQuestion);
        if (priceSql != null)
            return priceSql;

        // A price question we couldn't pin to a record must NOT fall through to the count/list logic
        // (that once answered "سعره كام؟" with COUNT(*) of a price-history table)
        if (PriceQuestionPattern.IsMatch(userQuestion))
            return null;

        bool isCountQuery = Regex.IsMatch(userQuestion, @"\b[وف]?(كام|كم|عدد(?:هم|ها)?)\b", RegexOptions.IgnoreCase);
        bool isListOrNameQuery = !isCountQuery && Regex.IsMatch(
            userQuestion,
            @"(?:اسم|إسم|أسماء|اسماء|أسامي|اسامي)(?:هم|ها|ه)?|\b[وف]?(إيه|ايه|ما\s+هي|ما\s+هو|عرض|هات|قولي|ممكن\s+تقول|تقول(?:ي|\s+لي)?|عرفني|وريني|موجود|مرتبط|هما|هم)\b",
            RegexOptions.IgnoreCase);

        // Pronouns may carry an attached "و" / "ف" ("وفيهم", "فدول"), so allow that prefix
        bool hasFollowUpPronoun = Regex.IsMatch(
            userQuestion,
            @"(?:اسم|إسم|أسماء|اسماء|أسامي|اسامي|عدد|كل)(?:هم|ها)|\b[وف]?(هما|هم|منهم|فيهم|فيها|فيه|دول|دي|ده|بتوعه|بتوعها|بتوعهم|ممكن\s+تقول|قولي)\b",
            RegexOptions.IgnoreCase);

        if (!isCountQuery && !isListOrNameQuery && !hasFollowUpPronoun)
            return null;

        // A follow-up to a question that was answered by the LLM (custom filters the graph doesn't know about):
        // let the LLM answer it too, since it sees the previous SQL in the conversation history.
        if (hasFollowUpPronoun && hasConversationHistory && string.IsNullOrWhiteSpace(_lastResolvedTargetTable))
            return null;

        var normalizedQuestion = NormalizeArabicText(userQuestion);

        // 1. Find all database entity values mentioned in the question (with substring deduplication so 'مستودع الشيخ زايد' eliminates 'الشيخ زايد')
        var matchedEntities = GetDeduplicatedMatchedEntities(normalizedQuestion);

        // 2. Strip matched entity names from the normalized question before scoring which Target Table the user is asking about!
        var normQuestionWithoutEntityValues = normalizedQuestion;
        foreach (var (_, entity) in matchedEntities)
        {
            normQuestionWithoutEntityValues = normQuestionWithoutEntityValues.Replace(entity.NormalizedName, " ", StringComparison.OrdinalIgnoreCase);

            // Also drop question words that fuzzily match the entity's words (handles typos like "العصمة"),
            // so "مستودع" inside "مستودع العاصمة" isn't mistaken for the table the user is asking about
            var entityTokens = TokenizeForMatching(entity.NormalizedName);
            var remainingWords = normQuestionWithoutEntityValues
                .Split(' ', StringSplitOptions.RemoveEmptyEntries)
                .Where(word =>
                {
                    var stripped = TokenizeForMatching(word);
                    return stripped.Length == 0 || !entityTokens.Any(et => IsFuzzyWordMatch(stripped[0], et));
                });
            normQuestionWithoutEntityValues = string.Join(' ', remainingWords);
        }

        var targetTable = FindBestTargetTableForQuestion(normQuestionWithoutEntityValues);

        // CASE C: Follow-up about a DIFFERENT kind of record that belongs to the previous answer's rows, e.g.
        // "كام ماكينة في مستودع العاصمة؟" -> "وفيهم منتجات إيه؟" = products of THOSE machines
        // (not all products, and not the warehouse's own products). Bare "فيه" ("there is") doesn't count.
        if (hasConversationHistory && matchedEntities.Count == 0 &&
            LinkedFollowUpPronounPattern.IsMatch(userQuestion) &&
            !string.IsNullOrWhiteSpace(targetTable) &&
            !string.IsNullOrWhiteSpace(_lastResolvedTargetTable) &&
            !targetTable.Equals(_lastResolvedTargetTable, StringComparison.OrdinalIgnoreCase))
        {
            // No key path found -> the LLM answers it (it sees the previous SQL in the conversation history)
            return TryResolveLinkedFollowUp(targetTable, isCountQuery);
        }

        // Conversational Context Inheritance:
        // e.g. Turn 1: "عندنا كام ماكينة مرتبطة بمستودع الشيخ زايد؟" -> Turn 2: "ممكن تقولي اسمهم إيه؟" or "طب وفي مستودع مدينة نصر؟"
        if (string.IsNullOrWhiteSpace(targetTable) && !string.IsNullOrWhiteSpace(_lastResolvedTargetTable))
        {
            targetTable = _lastResolvedTargetTable;
            if (matchedEntities.Count == 0 && _lastResolvedMatchedEntities is { Count: > 0 })
            {
                matchedEntities = _lastResolvedMatchedEntities;
            }
        }
        else if (hasFollowUpPronoun && matchedEntities.Count == 0 && _lastResolvedMatchedEntities is { Count: > 0 })
        {
            matchedEntities = _lastResolvedMatchedEntities;
        }

        if (string.IsNullOrWhiteSpace(targetTable) || !_tableSchemaMap.TryGetValue(targetTable, out var targetSchema))
            return null;

        var targetNameCol = GetTableDisplayColumn(targetTable);

        // CASE A: No specific entity filter mentioned (e.g. "عندنا كام ماكينة في المشروع؟", or follow-up "اسمهم إيه؟" after "عندنا كام مستودع؟")
        if (matchedEntities.Count == 0)
        {
            // Same kind of record as the previous answer + a pronoun ("وكام منتج فيهم؟", "اسمهم إيه؟"):
            // scope it to exactly the previous answer's rows
            if (hasConversationHistory && hasFollowUpPronoun &&
                _lastResolvedIdSubquery != null && _tablePrimaryKeyMap != null &&
                targetTable.Equals(_lastResolvedTargetTable, StringComparison.OrdinalIgnoreCase) &&
                _tablePrimaryKeyMap.TryGetValue(targetTable, out var scopedPk) &&
                (isCountQuery || (isListOrNameQuery && targetNameCol != null)))
            {
                var scopedWhere = $"t.[{scopedPk}] IN ({_lastResolvedIdSubquery})";
                return isCountQuery
                    ? $"SELECT COUNT(*) AS TotalCount FROM [{targetSchema}].[{targetTable}] t WHERE {scopedWhere}"
                    : $"SELECT TOP {MaxResultRows} t.[{targetNameCol}] FROM [{targetSchema}].[{targetTable}] t WHERE {scopedWhere}";
            }

            var cleanedForSimpleCheck = Regex.Replace(
                userQuestion,
                @"(?:\b(?:في|بـ|ب|داخل|جوه|كل اللي في)\s*(?:ال)?(?:مشروع|سيستم|نظام|داتا\s*بيز|داتابيز|تابيز|قاعدة\s*البيانات|برنامج|تطبيق|شركة)\b|\bعني\b)",
                " ",
                RegexOptions.IgnoreCase);

            var allRowsIds = _tablePrimaryKeyMap != null && _tablePrimaryKeyMap.TryGetValue(targetTable, out var allPk)
                ? $"SELECT [{allPk}] FROM [{targetSchema}].[{targetTable}]"
                : null;

            if (isCountQuery && !Regex.IsMatch(cleanedForSimpleCheck, @"\b(في|بـ|مرتبط|مرتبطة|تابعة|تابع|بتاع|اللي\s+في)\s+[\p{IsArabic}]{3,}", RegexOptions.IgnoreCase))
            {
                RememberResolved(targetTable, [], allRowsIds);
                return $"SELECT COUNT(*) AS TotalCount FROM [{targetSchema}].[{targetTable}]";
            }

            if (isListOrNameQuery && targetNameCol != null &&
                !Regex.IsMatch(cleanedForSimpleCheck, @"\b(في|بـ|مرتبط|مرتبطة|تابعة|تابع|بتاع|اللي\s+في)\s+[\p{IsArabic}]{3,}", RegexOptions.IgnoreCase))
            {
                RememberResolved(targetTable, [], allRowsIds);
                return $"SELECT TOP {MaxResultRows} [{targetNameCol}] FROM [{targetSchema}].[{targetTable}]";
            }

            return null;
        }

        // CASE B: Exactly 1 specific database entity value matched (e.g. 'مركز إنتاج البرمجيات' in Locations, or 'مستودع الشيخ زايد' in Warehouses)
        if (matchedEntities.Count == 1 && _tableForeignKeysMap != null)
        {
            var (filterTable, filterEntity) = matchedEntities[0];
            if (string.IsNullOrWhiteSpace(filterEntity.Id))
                return null;

            var idLiteral = int.TryParse(filterEntity.Id, out _) ? filterEntity.Id : $"N'{filterEntity.Id}'";

            // B1: Direct Foreign Key on targetTable -> filterTable (e.g. Machines.CurrentLocationId -> Locations.Id)
            if (_tableForeignKeysMap.TryGetValue(targetTable, out var targetFks))
            {
                var directFk = targetFks.FirstOrDefault(f => f.ReferencedTable.Equals(filterTable, StringComparison.OrdinalIgnoreCase));
                if (directFk != null)
                {
                    var directPk = _tablePrimaryKeyMap?.GetValueOrDefault(targetTable);
                    RememberResolved(targetTable, matchedEntities, directPk == null ? null
                        : $"SELECT [{directPk}] FROM [{targetSchema}].[{targetTable}] WHERE [{directFk.ParentColumn}] = {idLiteral}");

                    if (isCountQuery)
                    {
                        return $"SELECT COUNT(*) AS TotalCount FROM [{targetSchema}].[{targetTable}] WHERE [{directFk.ParentColumn}] = {idLiteral}";
                    }

                    if (targetNameCol != null)
                    {
                        return $"SELECT [{targetNameCol}] FROM [{targetSchema}].[{targetTable}] WHERE [{directFk.ParentColumn}] = {idLiteral}";
                    }
                }
            }

            // B2: Bridge / Junction Table linking targetTable and filterTable (e.g. MachineWarehouseAssignments linking Machines & Warehouses)
            var bestBridge = FindBestBridgeTable(targetTable, filterTable);
            if (bestBridge != null && _tableSchemaMap.TryGetValue(bestBridge.Value.BridgeTable, out var bridgeSchema))
            {
                var bridgeTargetPk = _tablePrimaryKeyMap?.GetValueOrDefault(targetTable);
                RememberResolved(targetTable, matchedEntities,
                    bridgeTargetPk != null && bestBridge.Value.FkToTarget.ReferencedColumn.Equals(bridgeTargetPk, StringComparison.OrdinalIgnoreCase)
                        ? $"SELECT [{bestBridge.Value.FkToTarget.ParentColumn}] FROM [{bridgeSchema}].[{bestBridge.Value.BridgeTable}] WHERE [{bestBridge.Value.FkToFilter.ParentColumn}] = {idLiteral}"
                        : null);

                if (isCountQuery)
                {
                    return $"SELECT COUNT(*) AS TotalCount FROM [{bridgeSchema}].[{bestBridge.Value.BridgeTable}] WHERE [{bestBridge.Value.FkToFilter.ParentColumn}] = {idLiteral}";
                }

                if (targetNameCol != null)
                {
                    var targetPk = _tablePrimaryKeyMap?.GetValueOrDefault(targetTable, "Id") ?? "Id";
                    return $"SELECT t.[{targetNameCol}] FROM [{targetSchema}].[{targetTable}] t INNER JOIN [{bridgeSchema}].[{bestBridge.Value.BridgeTable}] b ON t.[{targetPk}] = b.[{bestBridge.Value.FkToTarget.ParentColumn}] WHERE b.[{bestBridge.Value.FkToFilter.ParentColumn}] = {idLiteral}";
                }
            }
        }

        return null;
    }

    // Pronouns that point back at the previous answer's rows ("وفيهم", "منهم", "بتوعهم", "دول").
    // Bare "فيه" is excluded: in Egyptian it usually means "there is" ("فيه كام منتج؟").
    private static readonly Regex LinkedFollowUpPronounPattern = new(
        @"\b[وف]?(?:فيهم|فيها|منهم|منها|عليهم|عليها|بتوعهم|بتوعها|بتوعه|بتاعتهم|بتاعهم|دول)\b",
        RegexOptions.Compiled);

    private void RememberResolved(
        string targetTable,
        List<(string TableName, EntityValueItem Entity)> matchedEntities,
        string? idSubquery)
    {
        _lastResolvedTargetTable = targetTable;
        _lastResolvedMatchedEntities = matchedEntities;
        _lastResolvedIdSubquery = idSubquery;
    }

    /// <summary>
    /// Answers a follow-up about another table, scoped to the rows of the previous answer, by walking the
    /// database's own foreign keys (direct FK either way, or a bridge table). Works on any schema.
    /// Returns null when no key path exists, so the LLM handles it instead.
    /// </summary>
    private string? TryResolveLinkedFollowUp(string targetTable, bool isCountQuery)
    {
        var previousTable = _lastResolvedTargetTable;
        var previousIds = _lastResolvedIdSubquery;
        if (previousTable == null || previousIds == null ||
            _tableForeignKeysMap == null || _tableSchemaMap == null || _tablePrimaryKeyMap == null)
            return null;

        if (!_tableSchemaMap.TryGetValue(targetTable, out var targetSchema) ||
            !_tableSchemaMap.TryGetValue(previousTable, out var previousSchema) ||
            !_tablePrimaryKeyMap.TryGetValue(targetTable, out var targetPk) ||
            !_tablePrimaryKeyMap.TryGetValue(previousTable, out var previousPk))
            return null;

        const StringComparison Ic = StringComparison.OrdinalIgnoreCase;
        string? where = null;

        // 1. Target row points to the previous row (e.g. Trays.MachineId -> Machines)
        var fkToPrevious = _tableForeignKeysMap.GetValueOrDefault(targetTable)?
            .FirstOrDefault(f => f.ReferencedTable.Equals(previousTable, Ic) && f.ReferencedColumn.Equals(previousPk, Ic));
        if (fkToPrevious != null)
        {
            where = $"t.[{fkToPrevious.ParentColumn}] IN ({previousIds})";
        }

        // 2. Previous row points to the target row (e.g. Machines.CurrentLocationId -> Locations)
        if (where == null)
        {
            var fkFromPrevious = _tableForeignKeysMap.GetValueOrDefault(previousTable)?
                .FirstOrDefault(f => f.ReferencedTable.Equals(targetTable, Ic));
            if (fkFromPrevious != null)
            {
                where = $"t.[{fkFromPrevious.ReferencedColumn}] IN (SELECT p.[{fkFromPrevious.ParentColumn}] FROM [{previousSchema}].[{previousTable}] p WHERE p.[{previousPk}] IN ({previousIds}))";
            }
        }

        // 3. Chain of keys (2–3 hops): an ownership chain (MachineTrays -> MachineConfigurations -> Machines)
        //    or a bridge table (Products <- MachineProductPrices -> Machines)
        where ??= BuildForeignKeyPathFilter(targetTable, previousTable, $"[{previousPk}] IN ({previousIds})");

        if (where == null)
            return null;

        var nameColumn = GetTableDisplayColumn(targetTable);
        if (!isCountQuery && nameColumn == null)
            return null;

        RememberResolved(targetTable, [], $"SELECT t.[{targetPk}] FROM [{targetSchema}].[{targetTable}] t WHERE {where}");

        return isCountQuery
            ? $"SELECT COUNT(*) AS TotalCount FROM [{targetSchema}].[{targetTable}] t WHERE {where}"
            : $"SELECT TOP {MaxResultRows} t.[{nameColumn}] FROM [{targetSchema}].[{targetTable}] t WHERE {where}";
    }

    // Forward = following the FK from the child row to the row it belongs to (many-to-one)
    private sealed record KeyEdge(string FromTable, string FromColumn, string ToTable, string ToColumn, bool Forward);

    // Undirected view of every foreign key (built once per schema load)
    private Dictionary<string, List<KeyEdge>>? _keyGraph;

    private Dictionary<string, List<KeyEdge>>? GetKeyGraph()
    {
        if (_keyGraph != null || _tableForeignKeysMap == null)
            return _keyGraph;

        var edges = new Dictionary<string, List<KeyEdge>>(StringComparer.OrdinalIgnoreCase);
        void AddEdge(KeyEdge e)
        {
            if (!edges.TryGetValue(e.FromTable, out var list))
                edges[e.FromTable] = list = [];
            list.Add(e);
        }

        foreach (var (childTable, fks) in _tableForeignKeysMap)
        {
            foreach (var fk in fks)
            {
                if (fk.ReferencedTable.Equals(childTable, StringComparison.OrdinalIgnoreCase))
                    continue; // self references (ParentId) don't help here
                AddEdge(new KeyEdge(childTable, fk.ParentColumn, fk.ReferencedTable, fk.ReferencedColumn, Forward: true));
                AddEdge(new KeyEdge(fk.ReferencedTable, fk.ReferencedColumn, childTable, fk.ParentColumn, Forward: false));
            }
        }

        return _keyGraph = edges;
    }

    /// <summary>
    /// Best foreign-key path (either direction, max 3 hops) from <paramref name="targetTable"/> to
    /// <paramref name="sourceTable"/>, returned as a WHERE condition on alias "t" of the target table, built from
    /// nested IN-subqueries ending in <paramref name="sourceRowsCondition"/> on the source table.
    /// </summary>
    private string? BuildForeignKeyPathFilter(string targetTable, string sourceTable, string sourceRowsCondition)
    {
        var best = FindBestForeignKeyPath(targetTable, sourceTable);
        if (best == null || _tableSchemaMap == null)
            return null;

        // Build from the source end back to the target: alias a{n} ... a1, target alias is "t"
        string condition = $"a{best.Count}.{sourceRowsCondition}";
        for (int i = best.Count - 1; i >= 0; i--)
        {
            var edge = best[i];
            var innerAlias = $"a{i + 1}";
            if (!_tableSchemaMap.TryGetValue(edge.ToTable, out var innerSchema))
                return null;

            var outerAlias = i == 0 ? "t" : $"a{i}";
            condition = $"{outerAlias}.[{edge.FromColumn}] IN (SELECT {innerAlias}.[{edge.ToColumn}] FROM [{innerSchema}].[{edge.ToTable}] {innerAlias} WHERE {condition})";
        }

        return condition;
    }

    /// <summary>
    /// Ready-made JOIN chain between two tables for the LLM prompt, e.g.
    /// "JOIN PATH Sales -> Warehouses: FROM [Sales].[Sales] t0 JOIN [Machines].[Machines] t1 ON t1.[Id] = t0.[MachineId] JOIN ..."
    /// Only for paths of 2+ hops — a direct FK is already visible in the schema as FK->.
    /// </summary>
    private string? BuildJoinPathHint(string fromTable, string toTable)
    {
        var path = FindBestForeignKeyPath(fromTable, toTable);
        if (path == null || path.Count < 2 || _tableSchemaMap == null ||
            !_tableSchemaMap.TryGetValue(fromTable, out var fromSchema))
            return null;

        var sb = new StringBuilder($"JOIN PATH {fromTable} -> {toTable}: FROM [{fromSchema}].[{fromTable}] t0");
        for (int i = 0; i < path.Count; i++)
        {
            var edge = path[i];
            if (!_tableSchemaMap.TryGetValue(edge.ToTable, out var schema))
                return null;
            sb.Append($" JOIN [{schema}].[{edge.ToTable}] t{i + 1} ON t{i + 1}.[{edge.ToColumn}] = t{i}.[{edge.FromColumn}]");
        }

        return sb.ToString();
    }

    private static readonly Regex FollowUpMarkerPattern = new(
        @"(?:اسم|إسم|أسام|اسام|أسماء|اسماء|عدد|سعر|تمن|ثمن|مكان|عنوان)(?:هم|ها|ه)\b" +
        @"|\b[وف]?(?:هما|هم|هي|هو|منهم|منها|فيهم|فيها|عليهم|عليها|بتوعهم|بتوعها|بتوعه|بتاعه|بتاعها|بتاعتهم|دول|دي|ده|دا)\b" +
        @"|^\s*(?:طب|طيب)\b|^\s*و(?:في|كام|كم|ايه|إيه|مين|فين|اسم|أسام|اسام|عدد|سعر)",
        RegexOptions.Compiled);

    /// <summary>
    /// True when the question leans on the previous one: a pronoun / "طب" / leading "و", or it names nothing of
    /// its own (no table concept, no record). A complete new question ("المنتجات اللي في مكينة 2") is NOT a follow-up,
    /// so the previous conversation must not leak into its SQL.
    /// </summary>
    /// <summary>A pronoun / "طب" / leading "و" that points back at the previous answer ("ودول؟", "طب وفيهم؟").</summary>
    public bool HasFollowUpMarker(string userQuestion) => FollowUpMarkerPattern.IsMatch(userQuestion);

    public bool LooksLikeFollowUp(string userQuestion)
    {
        if (FollowUpMarkerPattern.IsMatch(userQuestion))
            return true;

        var normalized = NormalizeArabicText(userQuestion);
        return GetConceptAnchorTables(normalized).Count == 0 && GetDeduplicatedMatchedEntities(normalized).Count == 0;
    }

    private static readonly Regex DataQuestionWordsPattern = new(
        @"\b[وف]?(?:كام|كم|عدد|عددهم|إجمالي|اجمالي|مجموع|متوسط|أسماء|اسماء|أسامي|اسامي|اسم|اسمه|اسمها|اسمهم|سعر|سعره|أسعار|اسعار|بكام|بكم|تمن|أغلى|اغلى|أرخص|ارخص|أكتر|اكتر|أكثر|اكثر|أقل|اقل|قائمة|ليست[هة]|مين|فين|إمتى|امتى|آخر|اخر)\b",
        RegexOptions.Compiled);

    /// <summary>
    /// True when the utterance asks about the database (counts, names, prices, a table concept or a record name).
    /// Everything else ("قولي نكتة", "الجو عامل إيه") is ordinary conversation.
    /// </summary>
    public bool LooksLikeDataQuestion(string utterance)
    {
        // "عامل إيه" is "how is it going", not "عامل" (worker -> employees table)
        utterance = Regex.Replace(utterance, @"(?:عامل|عامله|عاملة|عاملين)\s+(?:إيه|ايه)", " ");

        if (DataQuestionWordsPattern.IsMatch(utterance))
            return true;

        // A personal question to the agent itself ("بتحب الأكل المصري؟", "إيه رأيك في ...؟") is conversation,
        // even if it mentions a word that is also a table concept (أكل -> products in a restaurant database)
        if (Regex.IsMatch(utterance, @"\b[وف]?(?:بتحب|بتحبي|بتكره|تحب|رأيك|رايك|نفسك|بتفضل|تفضل|عمرك)\b"))
            return false;

        var normalized = NormalizeArabicText(utterance);
        return GetConceptAnchorTables(normalized).Count > 0 ||
               GetDeduplicatedMatchedEntities(normalized).Any(e => !IsGenericDomainWord(e.Entity.NormalizedName));
    }

    // Matches general "what data/tables are in this project/system?" questions without naming a specific entity/noun
    private static readonly Regex SchemaOverviewPattern = new(
        @"^\s*(?:قولي\s+|ممكن\s+تقولي\s+|عرفني\s+|عايز\s+اعرف\s+|عايز\s+أعرف\s+)?(?:(?:إيه|ايه|ما\s+هي)\s+(?:اللي|الي|(?:كل\s+)?(?:ال)?(?:بيانات|حاجات|جداول|أقسام|معلومات)\s+(?:اللي|الي)?)\s*(?:موجود[ةه]?\s+)?(?:في|بـ|ب|جوه|داخل)\s*(?:ال)?(?:مشروع|سيستم|نظام|داتا\s*بيز|داتابيز|قاعدة\s*البيانات|برنامج|شركة)|(?:ال)?(?:مشروع|سيستم|نظام|داتا\s*بيز|داتابيز)\s+(?:ده\s+)?فيه\s+(?:إيه|ايه)|عندنا\s+(?:إيه|ايه)\s+(?:في|جوه)\s+(?:ال)?(?:مشروع|سيستم|نظام|داتا\s*بيز|داتابيز))\s*[؟?.!]*\s*$",
        RegexOptions.IgnoreCase | RegexOptions.Compiled);

    /// <summary>
    /// Answers general overview questions ("إيه اللي في المشروع؟", "إيه البيانات اللي في السيستم؟")
    /// dynamically from whatever tables exist in the connected database.
    /// </summary>
    public async Task<string?> TryAnswerSchemaOverviewAsync(string utterance)
    {
        if (!SchemaOverviewPattern.IsMatch(utterance))
            return null;

        await GetDatabaseSchemaAsync();
        var topics = GetVocabularyTerms(maxTerms: 6);
        if (topics.Count > 0)
        {
            return $"السيستم عندك فيه بيانات عن: {string.Join("، و", topics)}. تحب تسألني عن إيه فيهم؟";
        }

        if (_tableSchemaMap is { Count: > 0 })
        {
            return $"الداتا بيز عندك فيها {_tableSchemaMap.Count} جدول جاهزين، تقدر تسألني عن الأعداد أو الأسامي أو الإجماليات اللي فيها.";
        }

        return null;
    }

    // A specific record ("مستودع العاصمة", "مكينة 1") or a per-group question ("في كل مستودع", "لكل فرع", "حسب الفئة")
    private static bool NeedsLinkedTables(string question, bool mentionsSpecificRecord) =>
        mentionsSpecificRecord ||
        Regex.IsMatch(question, @"(?:في|ب)\s*كل\s|\bلكل\s|\bحسب\s", RegexOptions.IgnoreCase);

    /// <summary>
    /// The FROM / JOIN / WHERE part of a query, written by the code from the database keys.
    /// The LLM only writes what goes after SELECT (and GROUP BY / ORDER BY), using the aliases t0..tN.
    /// </summary>
    public sealed record JoinSkeleton(
        string FromClause,
        IReadOnlyList<(string Alias, string Table)> Tables,
        bool IsCountQuestion,
        bool IsPerGroupQuestion,
        bool NeedsModelOrdering)
    {
        /// <summary>
        /// True: the model only has to write "SELECT ..." and generation stops at FROM (much shorter output — on a CPU
        /// every generated token costs ~0.15 s); GROUP BY is derived by the code. False for "أكتر / أغلى / أقل ..."
        /// questions, whose ORDER BY the model must write itself.
        /// </summary>
        public bool StopAtFrom => !NeedsModelOrdering;

        public string PromptText =>
            "READY JOINS (written from the database keys — already correct; use these aliases " +
            string.Join(", ", Tables.Select(t => $"{t.Alias} = {t.Table}")) + "):\n" + FromClause +
            (StopAtFrom
                ? "\nWrite ONLY the SELECT part using these aliases, e.g. SELECT COUNT(*) / SELECT SUM(t0.[Col]) / SELECT t1.[Name], COUNT(*). The code adds FROM, JOIN, WHERE and GROUP BY."
                : "\nWrite the query as: SELECT <what the question asks, using these aliases> " + FromClause + " [GROUP BY ...] ORDER BY ...");
    }

    /// <summary>
    /// When the question links exactly two things that are 2+ keys apart (e.g. "إجمالي مبيعات مستودع العاصمة"
    /// = Sales ... Warehouses), the code builds the JOIN chain and the record filter itself — the part small models get wrong.
    /// </summary>
    public JoinSkeleton? BuildJoinSkeleton(string userQuestion)
    {
        if (_tableSchemaMap == null || _tablePrimaryKeyMap == null)
            return null;

        var normalizedQuestion = NormalizeArabicText(userQuestion);
        var entities = GetDeduplicatedMatchedEntities(normalizedQuestion)
            .Where(m => !IsGenericDomainWord(m.Entity.NormalizedName) && !string.IsNullOrWhiteSpace(m.Entity.Id))
            .ToList();

        // One record at most (two different "بيبسي" records or a name found in two tables is ambiguous -> let the LLM decide)
        if (entities.Count > 1 || !NeedsLinkedTables(userQuestion, entities.Count > 0))
            return null;

        var anchors = GetConceptAnchorTables(normalizedQuestion)
            .Concat(entities.Select(e => e.TableName))
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToList();
        if (anchors.Count != 2)
            return null;

        var entity = entities.Count == 1 ? entities[0] : default;
        var mainTable = entities.Count == 1
            ? anchors.First(a => !a.Equals(entity.TableName, StringComparison.OrdinalIgnoreCase))
            : anchors[0];
        var otherTable = anchors.First(a => !a.Equals(mainTable, StringComparison.OrdinalIgnoreCase));

        var path = FindBestForeignKeyPath(mainTable, otherTable);
        if (path == null || path.Count < 2 || !_tableSchemaMap.TryGetValue(mainTable, out var mainSchema))
            return null;

        var tables = new List<(string Alias, string Table)> { ("t0", mainTable) };
        var sb = new StringBuilder($"FROM [{mainSchema}].[{mainTable}] t0");
        for (int i = 0; i < path.Count; i++)
        {
            var edge = path[i];
            if (!_tableSchemaMap.TryGetValue(edge.ToTable, out var schema))
                return null;
            sb.Append($" JOIN [{schema}].[{edge.ToTable}] t{i + 1} ON t{i + 1}.[{edge.ToColumn}] = t{i}.[{edge.FromColumn}]");
            tables.Add(($"t{i + 1}", edge.ToTable));
        }

        if (entities.Count == 1 && _tablePrimaryKeyMap.TryGetValue(entity.TableName, out var entityPk))
        {
            var alias = tables.Last(t => t.Table.Equals(entity.TableName, StringComparison.OrdinalIgnoreCase)).Alias;
            var idLiteral = long.TryParse(entity.Entity.Id, out _) ? entity.Entity.Id : $"N'{entity.Entity.Id.Replace("'", "''")}'";
            sb.Append($" WHERE {alias}.[{entityPk}] = {idLiteral}");
        }

        return new JoinSkeleton(
            sb.ToString(),
            tables,
            IsCountQuestion: Regex.IsMatch(userQuestion, @"\b[وف]?(كام|كم|عدد)", RegexOptions.IgnoreCase),
            IsPerGroupQuestion: Regex.IsMatch(userQuestion, @"(?:في|ب)\s*كل\s|\bلكل\s|\bحسب\s", RegexOptions.IgnoreCase),
            NeedsModelOrdering: SuperlativePattern.IsMatch(userQuestion));
    }

    private static readonly Regex SuperlativePattern = new(
        @"(?:أكتر|اكتر|أكثر|اكثر|أغلى|اغلى|أعلى|اعلى|أكبر|اكبر|أقل|اقل|أرخص|ارخص|أصغر|اصغر|أحسن|احسن|أسوأ|اسوأ|أوحش|اوحش|أحدث|احدث|أقدم|اقدم)",
        RegexOptions.Compiled);

    private static readonly Regex AggregatePattern = new(@"\b(?:COUNT|SUM|AVG|MIN|MAX)\s*\(", RegexOptions.Compiled | RegexOptions.IgnoreCase);

    /// <summary>Splits a SELECT list on commas that are not inside parentheses.</summary>
    private static List<string> SplitSelectList(string selectList)
    {
        var items = new List<string>();
        int depth = 0, start = 0;
        for (int i = 0; i < selectList.Length; i++)
        {
            if (selectList[i] == '(') depth++;
            else if (selectList[i] == ')') depth--;
            else if (selectList[i] == ',' && depth == 0)
            {
                items.Add(selectList[start..i].Trim());
                start = i + 1;
            }
        }

        items.Add(selectList[start..].Trim());
        return items.Where(i => i.Length > 0).ToList();
    }

    /// <summary>
    /// Keeps the LLM's SELECT list (+ GROUP BY / ORDER BY) and puts the code-built JOIN skeleton under it.
    /// Unqualified columns get the alias of the joined table that has them. Returns the LLM's SQL unchanged
    /// when it can't be merged safely.
    /// </summary>
    public string ApplyJoinSkeleton(string modelSql, JoinSkeleton skeleton)
    {
        if (_tableColumnsMap == null || string.IsNullOrWhiteSpace(modelSql))
            return modelSql;

        // The model may stop right before FROM (StopAtFrom) or write the whole query
        var match = Regex.Match(modelSql, @"^\s*SELECT\s+(?<select>.+?)(?:\s+FROM\s+.*)?\s*;?\s*$", RegexOptions.IgnoreCase | RegexOptions.Singleline);
        if (!match.Success || Regex.IsMatch(match.Groups["select"].Value, @"\bSELECT\b", RegexOptions.IgnoreCase))
            return modelSql; // nested SELECT in the column list — leave it alone

        var aliases = skeleton.Tables.ToDictionary(t => t.Alias, t => t.Table, StringComparer.OrdinalIgnoreCase);

        // The model's own aliases ("FROM [Sales].[Sales] s JOIN [MasterData].[Warehouses] w") -> table names
        var modelAliases = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (Match m in Regex.Matches(modelSql,
                     @"\b(?:FROM|JOIN)\s+(?:\[?\w+\]?\s*\.\s*)?\[?(?<table>\w+)\]?(?:\s+(?:AS\s+)?(?<alias>(?!(?:ON|JOIN|WHERE|INNER|LEFT|RIGHT|FULL|CROSS|GROUP|ORDER|HAVING)\b)[A-Za-z_]\w*))?",
                     RegexOptions.IgnoreCase))
        {
            if (m.Groups["alias"].Success)
                modelAliases[m.Groups["alias"].Value] = m.Groups["table"].Value;
        }

        string? AliasOfTable(string table) =>
            skeleton.Tables.FirstOrDefault(t => t.Table.Equals(table, StringComparison.OrdinalIgnoreCase)).Alias;

        // Alias of the first joined table that has this column (main table t0 first)
        string? OwnerOf(string column) => skeleton.Tables.FirstOrDefault(t =>
            _tableColumnsMap.TryGetValue(t.Table, out var cols) &&
            cols.Contains(column, StringComparer.OrdinalIgnoreCase)).Alias;

        string Qualify(string part)
        {
            // 1. Qualified references: our alias stays; a table name or the model's own alias is mapped to our alias
            part = Regex.Replace(part, @"(?<![\w\]])(?<q>\[?[A-Za-z_]\w*\]?)\s*\.\s*(?<c>\[\w+\]|[A-Za-z_]\w*)", m =>
            {
                var qualifier = m.Groups["q"].Value.Trim('[', ']');
                var column = m.Groups["c"].Value.Trim('[', ']');

                // 1a. an alias the model defined in its own FROM/JOIN -> our alias of that table
                if (modelAliases.TryGetValue(qualifier, out var modelTable) && AliasOfTable(modelTable) is { } mapped)
                    return $"{mapped}.[{column}]";
                // 1b. already one of our aliases, or a table name
                if (aliases.ContainsKey(qualifier))
                    return $"{qualifier}.[{column}]";
                var alias = AliasOfTable(qualifier) ?? OwnerOf(column);
                return alias != null ? $"{alias}.[{column}]" : throw new FormatException();
            });

            // 2. [Col] without alias
            part = Regex.Replace(part, @"(?<![.\w\]])\[(?<col>\w+)\]", m =>
                OwnerOf(m.Groups["col"].Value) is { } alias ? $"{alias}.[{m.Groups["col"].Value}]" : m.Value);

            // 3. Bare Col without alias (not a function name, not an "AS name", not already qualified)
            return Regex.Replace(part, @"(?<![.\[\w])(?<!\bAS\s+)\b(?<col>[A-Za-z_]\w*)\b(?!\s*[.(\]])", m =>
                OwnerOf(m.Groups["col"].Value) is { } alias && !aliases.ContainsKey(m.Groups["col"].Value)
                    ? $"{alias}.[{m.Groups["col"].Value}]"
                    : m.Value,
                RegexOptions.IgnoreCase);
        }

        try
        {
            var select = Qualify(match.Groups["select"].Value.Trim());
            var groupBy = Regex.Match(modelSql, @"\bGROUP\s+BY\s+(?<g>.+?)(?=\s+(?:HAVING|ORDER\s+BY)\b|\s*;?\s*$)", RegexOptions.IgnoreCase | RegexOptions.Singleline);
            var having = Regex.Match(modelSql, @"\bHAVING\s+(?<h>.+?)(?=\s+ORDER\s+BY\b|\s*;?\s*$)", RegexOptions.IgnoreCase | RegexOptions.Singleline);
            var orderBy = Regex.Match(modelSql, @"\bORDER\s+BY\s+(?<o>.+?)\s*;?\s*$", RegexOptions.IgnoreCase | RegexOptions.Singleline);
            string? groupByText = groupBy.Success ? Qualify(groupBy.Groups["g"].Value.Trim()) : null;

            // "كام ..." but the model forgot to count (e.g. "SELECT t2.[Name] ... GROUP BY t2.[Name]")
            var items = SplitSelectList(select);
            if (skeleton.IsCountQuestion && !items.Any(i => AggregatePattern.IsMatch(i)))
            {
                if (skeleton.IsPerGroupQuestion)
                {
                    select += ", COUNT(*) AS TotalCount";
                }
                else
                {
                    select = "COUNT(*) AS TotalCount";
                    groupByText = null;
                }

                items = SplitSelectList(select);
            }

            // Aggregates next to plain columns need a GROUP BY on the plain ones (the model stopped before writing it)
            if (groupByText == null && items.Any(i => AggregatePattern.IsMatch(i)))
            {
                var plainColumns = items
                    .Where(i => !AggregatePattern.IsMatch(i))
                    .Select(i => Regex.Replace(i, @"^(?:TOP\s+\d+\s+|DISTINCT\s+)+", "", RegexOptions.IgnoreCase))
                    .Select(i => Regex.Replace(i, @"\s+(?:AS\s+)?\[?[\w؀-ۿ]+\]?\s*$", "", RegexOptions.IgnoreCase) is { Length: > 0 } stripped && stripped.Contains('.') ? stripped : i)
                    .Where(i => i.Length > 0)
                    .ToList();
                if (plainColumns.Count > 0)
                    groupByText = string.Join(", ", plainColumns);
            }

            var tail = new StringBuilder();
            if (groupByText != null)
                tail.Append(" GROUP BY ").Append(groupByText);
            if (having.Success)
                tail.Append(" HAVING ").Append(Qualify(having.Groups["h"].Value.Trim()));
            if (orderBy.Success)
                tail.Append(" ORDER BY ").Append(Qualify(orderBy.Groups["o"].Value.Trim()));

            return $"SELECT {select} {skeleton.FromClause}{tail}";
        }
        catch (FormatException)
        {
            return modelSql;
        }
    }

    /// <summary>
    /// Ownership chains (all keys pointing the same way: "tray belongs to config belongs to machine") beat
    /// paths through event/child tables that merely reference both ends (e.g. TrayJams, PriceHistory).
    /// </summary>
    private List<KeyEdge>? FindBestForeignKeyPath(string targetTable, string sourceTable)
    {
        var edges = GetKeyGraph();
        if (edges == null)
            return null;

        const StringComparison Ic = StringComparison.OrdinalIgnoreCase;

        // Breadth-first search collecting every path of up to 3 hops
        var foundPaths = new List<List<KeyEdge>>();
        var frontier = new List<List<KeyEdge>> { new() };
        for (int depth = 1; depth <= 3; depth++)
        {
            var next = new List<List<KeyEdge>>();
            foreach (var path in frontier)
            {
                var current = path.Count == 0 ? targetTable : path[^1].ToTable;
                if (!edges.TryGetValue(current, out var outgoing))
                    continue;

                foreach (var edge in outgoing)
                {
                    if (edge.ToTable.Equals(targetTable, Ic) || path.Any(p => p.FromTable.Equals(edge.ToTable, Ic)))
                        continue;

                    var extended = new List<KeyEdge>(path) { edge };
                    if (edge.ToTable.Equals(sourceTable, Ic))
                        foundPaths.Add(extended);
                    else
                        next.Add(extended);
                }
            }
            frontier = next;
        }

        if (foundPaths.Count == 0)
            return null;

        var targetStem = GetSingularStem(targetTable);
        var sourceStem = GetSingularStem(sourceTable);
        int PathScore(List<KeyEdge> path)
        {
            int score = -10 * path.Count; // shorter is better
            if (path.All(e => e.Forward) || path.All(e => !e.Forward))
                score += 100;             // ownership chain

            // Intermediate tables: named after the two ends is good; history / log / audit / event tables are not
            score += path.Skip(1).Select(e => e.FromTable).Sum(table =>
                (table.Contains(targetStem, Ic) ? 10 : 0) +
                (table.Contains(sourceStem, Ic) ? 10 : 0) +
                (Regex.IsMatch(table, "History|Log|Audit|Archive|Alert|Jam|Reading|Error", RegexOptions.IgnoreCase) ? -30 : 0));
            return score;
        }

        return foundPaths.OrderByDescending(PathScore).First();
    }

    private static readonly Regex PriceQuestionPattern = new(
        @"(?:سعر|أسعار|اسعار|تمن|ثمن|بكام|بكم|تكلف)",
        RegexOptions.Compiled);

    private static readonly Regex CostQuestionPattern = new(
        @"(?:تكلف|سعر\s+(?:الشراء|التكلفة|التكلفه|الجملة|الجمله)|اشتريناه|بنشتريه)",
        RegexOptions.Compiled);

    /// <summary>
    /// Generic "price of X" resolver: X must be ONE matched record whose table has a price-like column.
    /// Works on any database whose tables have columns like Price / SellingPrice / UnitPrice / Cost.
    /// </summary>
    private string? TryResolvePriceOfEntity(string userQuestion)
    {
        if (_tableColumnsMap == null || _tableSchemaMap == null || _tablePrimaryKeyMap == null)
            return null;

        if (!PriceQuestionPattern.IsMatch(userQuestion))
            return null;

        bool wantsCost = CostQuestionPattern.IsMatch(userQuestion);
        var matched = GetDeduplicatedMatchedEntities(NormalizeArabicText(userQuestion));

        // Follow-up like "طب وسعره كام؟" — reuse the record from the previous question
        // (only with a pronoun, so "أسعار المنتجات إيه؟" is NOT answered with the previous record's price)
        if (matched.Count == 0 && _lastResolvedMatchedEntities is { Count: > 0 } &&
            Regex.IsMatch(userQuestion, @"(?:سعر|تمن|ثمن)(?:ه|ها|هم)\b|\b(?:ده|دي|دا|بتاعه|بتاعها)\b"))
            matched = _lastResolvedMatchedEntities;

        var candidates = matched
            .Select(m => (m.TableName, m.Entity, PriceColumn: FindPriceColumn(m.TableName, wantsCost)))
            .Where(c => c.PriceColumn != null && !string.IsNullOrWhiteSpace(c.Entity.Id))
            .ToList();

        // Records with a price must all come from ONE table (a few same-named records are fine,
        // e.g. two products both called "بيبسي" -> answer with both prices)
        if (candidates.Count == 0 || candidates.Count > 5 ||
            candidates.Select(c => c.TableName).Distinct(StringComparer.OrdinalIgnoreCase).Count() != 1)
            return null;

        var table = candidates[0].TableName;
        var priceColumn = candidates[0].PriceColumn!;
        if (!_tablePrimaryKeyMap.TryGetValue(table, out var pk) || !_tableSchemaMap.TryGetValue(table, out var schema))
            return null;

        static string ToLiteral(string id) => long.TryParse(id, out _) ? id : $"N'{id.Replace("'", "''")}'";

        RememberResolved(
            table,
            candidates.Select(c => (c.TableName, c.Entity)).ToList(),
            $"SELECT [{pk}] FROM [{schema}].[{table}] WHERE [{pk}] IN ({string.Join(", ", candidates.Select(c => ToLiteral(c.Entity.Id)).Distinct())})");

        if (candidates.Count == 1)
        {
            return $"SELECT [{priceColumn}] AS Price FROM [{schema}].[{table}] WHERE [{pk}] = {ToLiteral(candidates[0].Entity.Id)}";
        }

        var displayColumn = GetTableDisplayColumn(table) ?? candidates[0].Entity.ColumnName;
        var idList = string.Join(", ", candidates.Select(c => ToLiteral(c.Entity.Id)).Distinct());
        return $"SELECT [{displayColumn}] AS Name, [{priceColumn}] AS Price FROM [{schema}].[{table}] WHERE [{pk}] IN ({idList})";
    }

    private string? FindPriceColumn(string tableName, bool wantsCost)
    {
        if (_tableColumnsMap == null || !_tableColumnsMap.TryGetValue(tableName, out var columns))
            return null;

        var priceColumns = columns
            .Where(c => c.Contains("Price", StringComparison.OrdinalIgnoreCase) ||
                        c.Contains("Cost", StringComparison.OrdinalIgnoreCase))
            .ToList();

        if (priceColumns.Count == 0)
            return null;

        int Score(string col)
        {
            bool isCost = col.Contains("Cost", StringComparison.OrdinalIgnoreCase) ||
                          col.Contains("Purchase", StringComparison.OrdinalIgnoreCase);
            int score = wantsCost == isCost ? 100 : 0;
            if (col.Contains("Sell", StringComparison.OrdinalIgnoreCase) || col.Contains("Sale", StringComparison.OrdinalIgnoreCase)) score += 20;
            if (col.Contains("Default", StringComparison.OrdinalIgnoreCase) || col.Equals("Price", StringComparison.OrdinalIgnoreCase)) score += 10;
            if (col.Contains("Old", StringComparison.OrdinalIgnoreCase) || col.Contains("Previous", StringComparison.OrdinalIgnoreCase)) score -= 50;
            return score;
        }

        return priceColumns.OrderByDescending(Score).First();
    }

    private (string BridgeTable, ForeignKeyInfo FkToTarget, ForeignKeyInfo FkToFilter)? FindBestBridgeTable(
        string targetTable,
        string filterTable)
    {
        if (_tableForeignKeysMap == null || _tableSchemaMap == null)
            return null;

        var targetStem = GetSingularStem(targetTable);
        var filterStem = GetSingularStem(filterTable);
        _tableSchemaMap.TryGetValue(targetTable, out var targetSchema);
        _tableSchemaMap.TryGetValue(filterTable, out var filterSchema);

        var candidates = new List<(string BridgeTable, ForeignKeyInfo FkToTarget, ForeignKeyInfo FkToFilter, int Score)>();

        foreach (var (bridgeTable, bridgeFks) in _tableForeignKeysMap)
        {
            var fkToTarget = bridgeFks.FirstOrDefault(f => f.ReferencedTable.Equals(targetTable, StringComparison.OrdinalIgnoreCase));
            var fkToFilter = bridgeFks.FirstOrDefault(f => f.ReferencedTable.Equals(filterTable, StringComparison.OrdinalIgnoreCase));
            if (fkToTarget == null || fkToFilter == null)
                continue;

            int score = 10;
            if (bridgeTable.Contains(targetStem, StringComparison.OrdinalIgnoreCase))
                score += 45;
            if (bridgeTable.Contains(filterStem, StringComparison.OrdinalIgnoreCase))
                score += 45;

            if (_tableSchemaMap.TryGetValue(bridgeTable, out var bSchema))
            {
                if (string.Equals(bSchema, targetSchema, StringComparison.OrdinalIgnoreCase) ||
                    string.Equals(bSchema, filterSchema, StringComparison.OrdinalIgnoreCase))
                {
                    score += 20;
                }
            }

            // Pure bridge tables typically have only 2 FKs (the 2 linked entities)
            if (bridgeFks.Count == 2)
                score += 15;

            candidates.Add((bridgeTable, fkToTarget, fkToFilter, score));
        }

        if (candidates.Count == 0)
            return null;

        var winner = candidates.OrderByDescending(c => c.Score).First();
        return (winner.BridgeTable, winner.FkToTarget, winner.FkToFilter);
    }

    private static string GetSingularStem(string tableName)
    {
        if (tableName.EndsWith("ies", StringComparison.OrdinalIgnoreCase) && tableName.Length > 4)
            return tableName[..^3] + "y";
        if (tableName.EndsWith("es", StringComparison.OrdinalIgnoreCase) && tableName.Length > 4 &&
            !tableName.EndsWith("ines", StringComparison.OrdinalIgnoreCase) &&
            !tableName.EndsWith("ouses", StringComparison.OrdinalIgnoreCase) &&
            !tableName.EndsWith("types", StringComparison.OrdinalIgnoreCase))
            return tableName[..^2];
        if (tableName.EndsWith("s", StringComparison.OrdinalIgnoreCase) && tableName.Length > 3)
            return tableName[..^1];
        return tableName;
    }

    // Normalized (ة->ه, أ->ا, ى->ي) Egyptian / MSA number words 1..20
    private static readonly Dictionary<string, string> SpokenNumberWords = new()
    {
        ["واحد"] = "1", ["واحده"] = "1", ["اتنين"] = "2", ["اثنين"] = "2", ["اثنان"] = "2", ["تلاته"] = "3", ["ثلاثه"] = "3",
        ["اربعه"] = "4", ["اربع"] = "4", ["خمسه"] = "5", ["خمس"] = "5", ["سته"] = "6", ["ست"] = "6", ["سبعه"] = "7", ["سبع"] = "7",
        ["تمانيه"] = "8", ["ثمانيه"] = "8", ["تمنيه"] = "8", ["تسعه"] = "9", ["تسع"] = "9", ["عشره"] = "10", ["عشر"] = "10",
        ["حداشر"] = "11", ["اتناشر"] = "12", ["تلتاشر"] = "13", ["اربعتاشر"] = "14", ["خمستاشر"] = "15",
        ["ستاشر"] = "16", ["سبعتاشر"] = "17", ["تمنتاشر"] = "18", ["تسعتاشر"] = "19", ["عشرين"] = "20"
    };

    /// <summary>
    /// Replaces a number word that follows another word ("مكينة اتنين", "فرع تلاتة") with digits.
    /// A number word at the start or after "كام" stays as is ("كام واحد منهم" keeps its meaning).
    /// </summary>
    private static string SpokenNumbersToDigits(string normalizedText) =>
        Regex.Replace(normalizedText, @"(?<=[\p{L}]{3,}\s+)(?<!(?:^|\s)(?:كام|كم)\s+)(?<n>[\p{L}]+)(?![\p{L}])", m =>
        {
            var word = m.Groups["n"].Value;
            return SpokenNumberWords.TryGetValue(word, out var digits) ? digits : word;
        });

    private List<(string TableName, EntityValueItem Entity)> GetDeduplicatedMatchedEntities(string normalizedQuestion)
    {
        var rawMatches = new List<(string TableName, EntityValueItem Entity)>();
        if (_tableEntityValuesMap == null)
            return rawMatches;

        // Spoken numbers -> digits, so "مكينة اتنين" (what Whisper writes) matches the record "مكينة 2"
        normalizedQuestion = SpokenNumbersToDigits(normalizedQuestion);

        var questionTokens = TokenizeForMatching(normalizedQuestion);

        // Pass 1: Direct normalized substring matches (e.g. "مستودع الشيخ زايد")
        foreach (var (tableName, entities) in _tableEntityValuesMap)
        {
            foreach (var entity in entities)
            {
                if (entity.NormalizedName.Length >= 3 &&
                    normalizedQuestion.Contains(entity.NormalizedName, StringComparison.OrdinalIgnoreCase))
                {
                    rawMatches.Add((tableName, entity));
                }
            }
        }

        // Pass 2: Word-by-word fuzzy match, tolerant to Whisper spelling mistakes
        //   "بمستودع العصمة الإدارية" -> "مستودع العاصمه الاداريه"  (ALL words present, "العصمة" ~ "العاصمة")
        //   but NOT "المبنى الإداري" (its word "المبنى" is missing from the question)
        var fullWordCandidates = new List<(string TableName, EntityValueItem Entity, string[] Tokens, int TotalTypos)>();
        var coreOnlyMatches = new List<(string TableName, EntityValueItem Entity)>();
        foreach (var (tableName, entities) in _tableEntityValuesMap)
        {
            foreach (var entity in entities)
            {
                if (rawMatches.Any(r => r.TableName == tableName && r.Entity.Id == entity.Id))
                    continue;

                var entityTokens = TokenizeForMatching(entity.NormalizedName);
                if (entityTokens.Length < 2)
                    continue; // single-word names are handled by the exact match in Pass 1

                var coreTokens = entityTokens[1..];

                var assignment = TryAssignTokens(entityTokens, questionTokens, usedIndices: null);
                if (assignment != null)
                {
                    fullWordCandidates.Add((tableName, entity, entityTokens, assignment.Value.TotalTypos));
                }
                else if (coreTokens.All(et => questionTokens.Contains(et)))
                {
                    // Core words only (e.g. "الشيخ زايد" for "مستودع الشيخ زايد") — exact words required, and never a
                    // generic concept word (e.g. "تعبئة ماكينة" must NOT match every question that just says "ماكينة")
                    var coreName = string.Join(' ', coreTokens);
                    if (coreName.Length >= 5 && !IsGenericDomainWord(coreName))
                    {
                        coreOnlyMatches.Add((tableName, entity));
                    }
                }
            }
        }

        // Competing names over the SAME question words: keep the best one only (more words, fewer typos).
        // e.g. "مستودع العاصمة الادارية" (3 words, 1 typo) wins over "إدارة المستودعات" (2 words, 3 typos),
        // while two different names in one question ("مستودع الشيخ زايد ومستودع مدينة نصر") both survive.
        var usedQuestionIndices = new HashSet<int>();
        foreach (var (_, entity) in rawMatches)
        {
            var exactAssignment = TryAssignTokens(TokenizeForMatching(entity.NormalizedName), questionTokens, usedQuestionIndices);
            if (exactAssignment != null)
                usedQuestionIndices.UnionWith(exactAssignment.Value.Indices);
        }

        foreach (var candidate in fullWordCandidates
                     .OrderByDescending(c => c.Tokens.Length)
                     .ThenBy(c => c.TotalTypos))
        {
            var assignment = TryAssignTokens(candidate.Tokens, questionTokens, usedQuestionIndices);
            if (assignment == null)
                continue;

            usedQuestionIndices.UnionWith(assignment.Value.Indices);
            rawMatches.Add((candidate.TableName, candidate.Entity));
        }

        if (rawMatches.Count == 0)
        {
            rawMatches.AddRange(coreOnlyMatches);
        }

        // Remove any shorter match whose NormalizedName is a substring of a longer matched entity's NormalizedName
        return rawMatches
            .Where(m => !rawMatches.Any(other =>
                other.Entity.NormalizedName.Length > m.Entity.NormalizedName.Length &&
                other.Entity.NormalizedName.Contains(m.Entity.NormalizedName, StringComparison.OrdinalIgnoreCase)))
            .OrderByDescending(m => m.Entity.NormalizedName.Length)
            // Same row matched through two name columns (Name + ArabicName) counts once
            .DistinctBy(m => (m.TableName.ToLowerInvariant(), m.Entity.Id))
            .ToList();
    }

    /// <summary>Splits normalized Arabic text into words without the attached prefixes (ب / و / ف / ل + ال).</summary>
    private static string[] TokenizeForMatching(string normalizedText) =>
        normalizedText
            .Split([' ', '؟', '?', '،', ',', '.'], StringSplitOptions.RemoveEmptyEntries)
            .Select(t => Regex.Replace(t, @"^(?:ب|و|ف|ل)?(?:ال)?", ""))
            .Where(t => t.Length >= 3)
            .ToArray();

    /// <summary>
    /// Assigns every entity word to a distinct (unused) question word that matches it with the fewest typos.
    /// Returns null if any entity word can't be found in the question.
    /// </summary>
    private static (int[] Indices, int TotalTypos)? TryAssignTokens(
        string[] entityTokens,
        string[] questionTokens,
        HashSet<int>? usedIndices)
    {
        var indices = new int[entityTokens.Length];
        var takenNow = new HashSet<int>();
        int totalTypos = 0;

        for (int e = 0; e < entityTokens.Length; e++)
        {
            int bestIndex = -1;
            int bestDistance = int.MaxValue;
            for (int q = 0; q < questionTokens.Length; q++)
            {
                if (takenNow.Contains(q) || (usedIndices?.Contains(q) ?? false))
                    continue;

                if (!IsFuzzyWordMatch(questionTokens[q], entityTokens[e]))
                    continue;

                int distance = ComputeLevenshteinDistance(questionTokens[q], entityTokens[e]);
                if (distance < bestDistance)
                {
                    bestDistance = distance;
                    bestIndex = q;
                }
            }

            if (bestIndex < 0)
                return null;

            indices[e] = bestIndex;
            takenNow.Add(bestIndex);
            totalTypos += bestDistance;
        }

        return (indices, totalTypos);
    }

    /// <summary>Same word allowing 1 typo (4-6 letters) or 2 typos (7+ letters): "عصمه" ~ "عاصمه", "مستعوده" ~ "مستودع".</summary>
    private static bool IsFuzzyWordMatch(string a, string b)
    {
        if (a.Equals(b, StringComparison.OrdinalIgnoreCase))
            return true;

        int maxLength = Math.Max(a.Length, b.Length);
        int allowedTypos = maxLength >= 7 ? 2 : maxLength >= 4 ? 1 : 0;
        return allowedTypos > 0 &&
               Math.Abs(a.Length - b.Length) <= allowedTypos &&
               ComputeLevenshteinDistance(a, b) <= allowedTypos;
    }

    private static bool IsGenericDomainWord(string normalizedText)
    {
        if (normalizedText.Contains(' '))
            return false;

        return UniversalDomainHints.Any(h => h.ArabicTerms.Any(ar =>
            normalizedText.Contains(NormalizeArabicText(ar), StringComparison.OrdinalIgnoreCase)));
    }

    /// <summary>True when the table name is the plural/singular of the keyword (Warehouses ~ warehouse, Categories ~ category).</summary>
    private static bool IsTableNameForKeyword(string tableName, string keyword) =>
        tableName.Equals(keyword, StringComparison.OrdinalIgnoreCase) ||
        tableName.Equals(keyword + "s", StringComparison.OrdinalIgnoreCase) ||
        tableName.Equals(keyword + "es", StringComparison.OrdinalIgnoreCase) ||
        (keyword.EndsWith('y') && tableName.Equals(keyword[..^1] + "ies", StringComparison.OrdinalIgnoreCase));

    private static bool EndsWithKeywordNoun(string tableName, string keyword) =>
        tableName.Length > keyword.Length + 1 && (
            tableName.EndsWith(keyword + "s", StringComparison.OrdinalIgnoreCase) ||
            tableName.EndsWith(keyword + "es", StringComparison.OrdinalIgnoreCase) ||
            (keyword.EndsWith('y') && tableName.EndsWith(keyword[..^1] + "ies", StringComparison.OrdinalIgnoreCase)));

    /// <summary>
    /// True when a word in the text STARTS with the Arabic term, optionally after attached prefixes
    /// (و / ف / ب / ل / ك + ال / لل). Prevents false hits inside other words, e.g. "مهم" (task) inside "اسمهم" (their names).
    /// </summary>
    private static bool ContainsArabicTermAtWordStart(string text, string term) =>
        Regex.IsMatch(
            text,
            @"(?<![\p{L}\p{Mn}])(?:[وفبلك])?(?:ال|لل)?" + Regex.Escape(term),
            RegexOptions.IgnoreCase);

    /// <summary>
    /// For every concept mentioned in the (normalized) question, the table that best represents it
    /// (e.g. "إجمالي مبيعات مستودع ..." -> Sales, Warehouses). Order follows the domain-hint list.
    /// </summary>
    private List<string> GetConceptAnchorTables(string normalizedQuestion)
    {
        var anchors = new List<string>();
        if (_formattedTableLines == null || _tableSchemaMap == null)
            return anchors;

        foreach (var (arabicTerms, englishTerms) in UniversalDomainHints)
        {
            bool mentioned = arabicTerms.Any(ar =>
                ar == "مكان"
                    ? Regex.IsMatch(normalizedQuestion, @"\b(ال)?مكان(?![ةه])\b", RegexOptions.IgnoreCase)
                    : ContainsArabicTermAtWordStart(normalizedQuestion, NormalizeArabicText(ar)));
            if (!mentioned)
                continue;

            var best = _formattedTableLines.Keys
                .Select(table => (Table: table, Score: ScoreTableForConcept(table, englishTerms)))
                .Where(x => x.Score >= 30)
                .OrderByDescending(x => x.Score)
                .ThenBy(x => x.Table.Length)
                .Select(x => x.Table)
                .FirstOrDefault();

            if (best != null && !anchors.Contains(best, StringComparer.OrdinalIgnoreCase))
                anchors.Add(best);
        }

        return anchors;
    }

    private static int ScoreTableForConcept(string tableName, string[] englishTerms)
    {
        var expandedTable = ExpandIdentifierAbbreviations(tableName);
        int best = 0;
        for (int i = 0; i < englishTerms.Length; i++)
        {
            var kw = englishTerms[i];
            int s = IsTableNameForKeyword(tableName, kw) || IsTableNameForKeyword(expandedTable, kw) ? 60
                : EndsWithKeywordNoun(tableName, kw) || EndsWithKeywordNoun(expandedTable, kw) ? 40
                : tableName.StartsWith(kw, StringComparison.OrdinalIgnoreCase) || expandedTable.StartsWith(kw, StringComparison.OrdinalIgnoreCase) ? 30
                : expandedTable.Contains(kw, StringComparison.OrdinalIgnoreCase) ? 20
                : 0;
            if (s > 0)
                best = Math.Max(best, s - (i * 2));
        }

        return best;
    }

    private string? FindBestTargetTableForQuestion(string normQuestionPart)
    {
        if (_formattedTableLines == null || _tableSchemaMap == null)
            return null;

        var matchedGroups = new List<string[]>();
        foreach (var (arabicTerms, englishTerms) in UniversalDomainHints)
        {
            bool matchedArabic = arabicTerms.Any(ar =>
                ar == "مكان"
                    ? Regex.IsMatch(normQuestionPart, @"\b(ال)?مكان(?![ةه])\b", RegexOptions.IgnoreCase)
                    : ContainsArabicTermAtWordStart(normQuestionPart, NormalizeArabicText(ar)));

            if (matchedArabic ||
                englishTerms.Any(en => normQuestionPart.Contains(en, StringComparison.OrdinalIgnoreCase)))
            {
                matchedGroups.Add(englishTerms);
            }
        }

        if (matchedGroups.Count == 0)
            return null;

        var scored = _formattedTableLines.Keys
            .Select(tableName =>
            {
                int score = 0;
                var schemaName = _tableSchemaMap[tableName];

                // Per concept group take the BEST keyword only (not the sum), so "StockTransfers" (stock+transfer)
                // can't beat "Warehouses" for "مستودع". Earlier keywords in a group are its primary meaning.
                foreach (var englishTerms in matchedGroups)
                {
                    int best = 0;
                    for (int i = 0; i < englishTerms.Length; i++)
                    {
                        var kw = englishTerms[i];
                        // English compound names put the main noun LAST: "MachineTrays" is trays, "TrayJams" is jams
                        int s = IsTableNameForKeyword(tableName, kw) ? 60
                            : EndsWithKeywordNoun(tableName, kw) ? 40
                            : tableName.StartsWith(kw, StringComparison.OrdinalIgnoreCase) ? 30
                            : tableName.Contains(kw, StringComparison.OrdinalIgnoreCase) ? 20
                            : 0;

                        if (s > 0)
                            best = Math.Max(best, s - (i * 2));
                    }

                    score += best;

                    if (englishTerms.Any(kw => schemaName.Contains(kw, StringComparison.OrdinalIgnoreCase)))
                        score += 10;
                }

                if (string.Equals(tableName, schemaName, StringComparison.OrdinalIgnoreCase))
                    score += 15;
                if (tableName.Length <= 12)
                    score += 5;

                return (TableName: tableName, Score: score);
            })
            .OrderByDescending(x => x.Score)
            .ThenBy(x => x.TableName.Length)
            .FirstOrDefault();

        return scored.Score >= 25 ? scored.TableName : null;
    }

    private string? GetTableDisplayColumn(string tableName)
    {
        if (_tableColumnsMap == null || !_tableColumnsMap.TryGetValue(tableName, out var cols))
            return null;

        return cols.FirstOrDefault(c => c.Equals("Name", StringComparison.OrdinalIgnoreCase))
            ?? cols.FirstOrDefault(c => c.Equals("ArName", StringComparison.OrdinalIgnoreCase))
            ?? cols.FirstOrDefault(c => c.Equals("ArabicName", StringComparison.OrdinalIgnoreCase))
            ?? cols.FirstOrDefault(c => c.Equals("Title", StringComparison.OrdinalIgnoreCase))
            ?? cols.FirstOrDefault(c => c.EndsWith("Name", StringComparison.OrdinalIgnoreCase));
    }

    /// <summary>
    /// Returns the relevant [Schema].[Table] definitions, Foreign Keys, and exact Database Value Grounding hints.
    /// Works dynamically on ANY database (Restaurant, Clinic, ERP, Vending, etc.) without hardcoding table names.
    /// </summary>
    /// <summary>
    /// Short, model-friendly type names (fewer prompt tokens). Text columns get no type at all —
    /// the prompt tells the model that an untyped column is text.
    /// </summary>
    private static string ToCompactType(string dataType) => dataType.ToLowerInvariant() switch
    {
        "nvarchar" or "varchar" or "nchar" or "char" or "ntext" or "text" or "sysname" => "",
        "bigint" or "int" or "smallint" or "tinyint" => "int",
        "decimal" or "numeric" or "money" or "smallmoney" or "float" or "real" => "num",
        "date" or "datetime" or "datetime2" or "smalldatetime" or "datetimeoffset" => "date",
        "time" => "time",
        "bit" => "bit",
        "uniqueidentifier" => "guid",
        _ => dataType
    };

    public async Task<string> GetRelevantSchemaAsync(string userQuestion, int maxTables = 10)
    {
        var fullSchema = await GetDatabaseSchemaAsync();
        if (_formattedTableLines == null || _tableSchemaMap == null)
        {
            return fullSchema;
        }

        var normalizedQuestion = NormalizeArabicText(userQuestion);

        // 1. Check if the user's question mentions any actual entity values stored in the database (with substring deduplication)!
        // A one-word value that is just a domain word (a type literally named "بيع") isn't the record the user means —
        // "كام عملية بيع" is about the Sales table, not the "بيع" transaction type — so it must not steer the schema.
        var matchedEntitiesList = GetDeduplicatedMatchedEntities(normalizedQuestion)
            .Where(m => !IsGenericDomainWord(m.Entity.NormalizedName))
            .ToList();
        var valueMatchedTables = matchedEntitiesList
            .Select(m => m.TableName)
            .ToHashSet(StringComparer.OrdinalIgnoreCase);

        var expandedEnglishKeywords = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var (arabicTerms, englishTerms) in UniversalDomainHints)
        {
            bool matchedArabic = arabicTerms.Any(ar =>
                ar == "مكان"
                    ? Regex.IsMatch(userQuestion, @"\b(ال)?مكان(?![ةه])\b", RegexOptions.IgnoreCase)
                    : ContainsArabicTermAtWordStart(userQuestion, ar));

            if (matchedArabic ||
                englishTerms.Any(en => userQuestion.Contains(en, StringComparison.OrdinalIgnoreCase)))
            {
                foreach (var en in englishTerms)
                {
                    expandedEnglishKeywords.Add(en);
                }
            }
        }

        var questionWords = userQuestion
            .Split([' ', '؟', '?', '،', ',', '.'], StringSplitOptions.RemoveEmptyEntries)
            .Where(w => w.Length >= 3)
            .ToArray();

        // First pass: compute base relevance scores for every table
        var baseScores = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        foreach (var tableName in _formattedTableLines.Keys)
        {
            int score = 0;
            var schemaName = _tableSchemaMap[tableName];
            var line = _formattedTableLines[tableName];

            // 1. Direct mention of table name in question
            if (userQuestion.Contains(tableName, StringComparison.OrdinalIgnoreCase))
                score += 50;

            // 2. Exact entity value match from the DB's rows!
            if (valueMatchedTables.Contains(tableName))
                score += 65;

            // 3. Partial word match against sample data
            if (_tableSampleDataMap != null && _tableSampleDataMap.TryGetValue(tableName, out var sampleData))
            {
                foreach (var word in questionWords)
                {
                    var stem = word.StartsWith("ال") && word.Length > 4 ? word[2..] : word;
                    if (sampleData.Contains(stem, StringComparison.OrdinalIgnoreCase))
                    {
                        score += 35;
                    }
                }
            }

            // 4. Universal domain keyword matches against table name, schema name, or columns
            foreach (var kw in expandedEnglishKeywords)
            {
                if (tableName.Contains(kw, StringComparison.OrdinalIgnoreCase))
                    score += 25;
                if (schemaName.Contains(kw, StringComparison.OrdinalIgnoreCase))
                    score += 10;
                if (line.Contains(kw, StringComparison.OrdinalIgnoreCase))
                    score += 5;
            }

            // 5. Prefer root/core entity tables (shorter names or where TableName matches SchemaName)
            if (string.Equals(tableName, schemaName, StringComparison.OrdinalIgnoreCase))
                score += 10;
            if (tableName.Length <= 12)
                score += 3;

            baseScores[tableName] = score;
        }

        // Second pass (Universal Bridge/Junction Table Discovery):
        // If two or more tables matched the user's question (e.g. Machines + Warehouses, or Doctors + Specialties),
        // boost any Bridge Table that has Foreign Keys pointing to 2+ matched tables!
        var matchedCoreTables = baseScores
            .Where(kvp => kvp.Value >= 25)
            .Select(kvp => kvp.Key)
            .ToHashSet(StringComparer.OrdinalIgnoreCase);

        if (_tableForeignKeysMap != null && matchedCoreTables.Count >= 2)
        {
            foreach (var (tableName, fks) in _tableForeignKeysMap)
            {
                var distinctMatchedRefs = fks
                    .Select(f => f.ReferencedTable)
                    .Where(refTable => matchedCoreTables.Contains(refTable))
                    .Distinct(StringComparer.OrdinalIgnoreCase)
                    .Count();

                if (distinctMatchedRefs >= 2)
                {
                    baseScores[tableName] = baseScores.GetValueOrDefault(tableName) + 85;
                }
            }
        }

        // Build relevance-sorted DB VALUE MATCH hints so the best bridge/target table is suggested first!
        var matchedEntityHints = new List<string>();
        foreach (var (tableName, entity) in matchedEntitiesList.OrderByDescending(x => x.Entity.NormalizedName.Length))
        {
            var schemaName = _tableSchemaMap[tableName];

            var fkRefsToThisTable = _tableForeignKeysMap?
                .SelectMany(kvp => kvp.Value
                    .Where(fk => fk.ReferencedTable.Equals(tableName, StringComparison.OrdinalIgnoreCase))
                    .Select(fk => (
                        RefTable: kvp.Key,
                        RefSchema: _tableSchemaMap.GetValueOrDefault(kvp.Key, "dbo"),
                        FkCol: fk.ParentColumn,
                        Score: baseScores.GetValueOrDefault(kvp.Key, 0))))
                .OrderByDescending(x => x.Score)
                .Take(3)
                .Select(x => $"FROM [{x.RefSchema}].[{x.RefTable}] WHERE [{x.FkCol}] = {entity.Id}")
                .ToList() ?? [];

            var fkHint = fkRefsToThisTable.Count > 0
                ? $" (best query for related records: {string.Join(" OR ", fkRefsToThisTable)})"
                : string.Empty;

            var pkName = _tablePrimaryKeyMap?.GetValueOrDefault(tableName, "Id") ?? "Id";
            matchedEntityHints.Add(
                $"DB VALUE MATCH: '{entity.Name}' is in [{schemaName}].[{tableName}].[{entity.ColumnName}] with Id = {entity.Id} " +
                $"(this record itself, e.g. its price/details: FROM [{schemaName}].[{tableName}] WHERE [{pkName}] = {entity.Id}){fkHint}");
        }

        var scoredTables = _formattedTableLines.Keys
            .Select(tableName => (
                TableName: tableName,
                Score: baseScores[tableName],
                Line: _formattedTableLines[tableName]))
            .OrderByDescending(x => x.Score)
            .ThenBy(x => x.TableName.Length)
            .ToList();

        bool hasStrongMatch = scoredTables.Count > 0 && scoredTables[0].Score >= 25;

        // Main table of every concept in the question ("مبيعات" -> Sales, "مستودع" -> Warehouses) + tables of matched values.
        // They go first in the schema, and the code (not the small LLM) works out how to JOIN them.
        // Only for questions that really link things (a specific record, or "في كل ...") — on simple questions
        // extra JOIN paths only tempt the small model into needless joins.
        var anchorTables = NeedsLinkedTables(userQuestion, matchedEntitiesList.Count > 0)
            ? GetConceptAnchorTables(normalizedQuestion)
                .Concat(valueMatchedTables)
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .Take(4)
                .ToList()
            : [];

        int tableBudget = hasStrongMatch ? Math.Max(4, anchorTables.Count) : maxTables;
        var topTables = anchorTables
            .Concat(scoredTables.Select(x => x.TableName))
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .Take(tableBudget)
            .ToList();

        var topLines = topTables.Select(t => _formattedTableLines[t]).ToList();

        var joinHints = new List<string>();
        for (int i = 0; i < anchorTables.Count && joinHints.Count < 2; i++)
        {
            for (int j = i + 1; j < anchorTables.Count && joinHints.Count < 2; j++)
            {
                var hint = BuildJoinPathHint(anchorTables[i], anchorTables[j]);
                if (hint != null)
                    joinHints.Add(hint);
            }
        }

        var resultBuilder = new StringBuilder();
        if (!hasStrongMatch && !string.IsNullOrWhiteSpace(_allTablesDirectoryLine))
        {
            resultBuilder.AppendLine(_allTablesDirectoryLine);
            resultBuilder.AppendLine("Detailed Tables:");
        }

        resultBuilder.AppendLine(string.Join(Environment.NewLine, topLines));

        if (joinHints.Count > 0)
        {
            resultBuilder.AppendLine(string.Join(Environment.NewLine, joinHints));
        }

        if (matchedEntityHints.Count > 0)
        {
            resultBuilder.AppendLine(string.Join(Environment.NewLine, matchedEntityHints.Distinct().Take(3)));
        }

        return resultBuilder.ToString().Trim();
    }

    public async Task<string> ExecuteQueryAsync(string sqlQuery)
    {
        if (string.IsNullOrWhiteSpace(sqlQuery))
            throw new ArgumentException("SQL query cannot be null or empty.", nameof(sqlQuery));

        if (_tableSchemaMap == null)
        {
            await GetDatabaseSchemaAsync();
        }

        var normalizedSql = NormalizeSqlQuery(sqlQuery);
        if (!string.Equals(sqlQuery.Trim(), normalizedSql.Trim(), StringComparison.Ordinal))
        {
            Console.WriteLine($"[SQL Normalized]  {normalizedSql}");
        }

        // Never let generated SQL modify the host application's database
        EnsureReadOnlyQuery(normalizedSql);

        try
        {
            return await RunReadOnlyQueryAsync(normalizedSql);
        }
        catch (SqlException ex) when (
            ex.Message.Contains("transport-level error", StringComparison.OrdinalIgnoreCase) ||
            ex.Message.Contains("Named Pipes Provider", StringComparison.OrdinalIgnoreCase) ||
            ex.Message.Contains("connection is broken", StringComparison.OrdinalIgnoreCase))
        {
            // LocalDB closes idle Named Pipes after a few minutes; clear the stale pooled pipe and retry immediately!
            SqlConnection.ClearAllPools();
            return await RunReadOnlyQueryAsync(normalizedSql);
        }
        catch (SqlException ex)
        {
            throw new InvalidOperationException($"SQL execution error: {ex.Message}\nGenerated SQL:\n{normalizedSql}", ex);
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Unexpected error executing SQL query: {ex.Message}\nGenerated SQL:\n{normalizedSql}", ex);
        }
    }

    /// <summary>
    /// Rejects a common semantic mismatch before execution: an explicit money/price question
    /// answered with a row count. The wording is database-agnostic and does not infer schema.
    /// </summary>
    public string? GetQueryIntentMismatch(string sql, string userQuestion)
    {
        if (string.IsNullOrWhiteSpace(sql) || string.IsNullOrWhiteSpace(userQuestion))
            return null;

        bool asksForMoney = Regex.IsMatch(
            userQuestion,
            @"(?:سعر|أسعار|اسعار|تمن|ثمن|بكام|بكم|مبلغ|قيم(?:ة|تها|ته)|إجمالي|اجمالي|مجموع)",
            RegexOptions.IgnoreCase);
        bool countsRows = Regex.IsMatch(sql, @"\bCOUNT\s*\(", RegexOptions.IgnoreCase);

        if (asksForMoney && countsRows)
        {
            return "Intent mismatch: the user asks for a monetary amount or price, but this query uses COUNT and returns a row count. " +
                   "Rewrite it to select or aggregate the relevant monetary column using the schema and the latest/asked-for record. " +
                   "Do not return COUNT unless the question explicitly asks for a count.";
        }

        return null;
    }

    /// <summary>
    /// Runs the query inside a transaction that is ALWAYS rolled back (defense in depth on top of
    /// <see cref="EnsureReadOnlyQuery"/>), with a timeout and a row cap.
    /// </summary>
    private async Task<string> RunReadOnlyQueryAsync(string sql)
    {
        await using var connection = new SqlConnection(_connectionString);
        await connection.OpenAsync();

        await using var transaction = await connection.BeginTransactionAsync(IsolationLevel.ReadCommitted);
        try
        {
            var rows = (await connection.QueryAsync(new CommandDefinition(
                sql,
                transaction: transaction,
                commandTimeout: QueryTimeoutSeconds))).Take(MaxResultRows).ToList();

            TranslateNumericCodesInRows(sql, rows);

            // Keep Arabic readable (no م escapes) so the LLM can phrase the answer from the raw result
            return JsonSerializer.Serialize(rows, ReadableJsonOptions);
        }
        finally
        {
            try { await transaction.RollbackAsync(); } catch { }
        }
    }

    /// <summary>
    /// Replaces raw numeric Status / Type / Priority codes (e.g. Status = 4) in returned query rows
    /// with their human-readable Arabic meaning from the database's code dictionary file ("مستلم بالكامل").
    /// </summary>
    private void TranslateNumericCodesInRows(string sql, List<dynamic> rows)
    {
        if (rows.Count == 0 || _numericCodeMappingsMap == null || _numericCodeMappingsMap.Count == 0)
            return;

        var fromMatch = Regex.Match(sql, @"\bFROM\s+\[\w+\]\.\[(?<table>\w+)\]", RegexOptions.IgnoreCase);
        if (!fromMatch.Success)
            return;

        var mainTable = fromMatch.Groups["table"].Value;
        foreach (var row in rows)
        {
            if (row is not IDictionary<string, object> dict)
                continue;

            foreach (var colName in dict.Keys.ToList())
            {
                var val = dict[colName];
                if (val == null)
                    continue;

                var valStr = val.ToString()?.Trim() ?? "";
                if (_numericCodeMappingsMap.TryGetValue($"{mainTable}.{colName}", out var codeMap) &&
                    codeMap.TryGetValue(valStr, out var arabicMeaning))
                {
                    // Take the primary concise label before '/' so spoken output is crisp (e.g. "مستلم بالكامل / مكتمل" -> "مستلم بالكامل")
                    dict[colName] = arabicMeaning.Split('/')[0].Trim();
                }
            }
        }
    }

    /// <summary>
    /// Allows only a single read-only SELECT / WITH statement. Throws for anything that could modify data or the server.
    /// </summary>
    private static void EnsureReadOnlyQuery(string sql)
    {
        // Remove comments, string literals and [bracketed identifiers] so keywords inside them don't count
        var stripped = Regex.Replace(sql, @"--[^\r\n]*|/\*[\s\S]*?\*/", " ");
        stripped = Regex.Replace(stripped, @"N?'(?:[^']|'')*'", "''");
        stripped = Regex.Replace(stripped, @"\[[^\]]*\]", "[x]");
        stripped = stripped.Trim().TrimEnd(';').Trim();

        if (!Regex.IsMatch(stripped, @"^(SELECT|WITH)\b", RegexOptions.IgnoreCase))
            throw new InvalidOperationException("Only read-only SELECT queries are allowed. The query must start with SELECT or WITH.");

        if (stripped.Contains(';'))
            throw new InvalidOperationException("Only a single SQL statement is allowed (no ';').");

        var forbidden = ForbiddenSqlKeywords.Match(stripped);
        if (forbidden.Success)
            throw new InvalidOperationException($"Forbidden SQL keyword '{forbidden.Value}'. Only read-only SELECT queries are allowed.");
    }

    private string NormalizeSqlQuery(string sql)
    {
        if (_tableSchemaMap == null || _tableSchemaMap.Count == 0)
            return sql;

        // 0. Ensure every single-quoted string literal containing Arabic characters has the Unicode N'...' prefix
        var normalized = Regex.Replace(
            sql,
            @"(?<![Nn])'(?=[^']*[\p{IsArabic}])",
            "N'");

        // 0b. Small models often emit MySQL/PostgreSQL "LIMIT n" — convert it to T-SQL "TOP n"
        var limitMatch = Regex.Match(normalized, @"\s+LIMIT\s+(?<n>\d+)\s*;?\s*$", RegexOptions.IgnoreCase);
        if (limitMatch.Success)
        {
            normalized = normalized[..limitMatch.Index];
            if (!Regex.IsMatch(normalized, @"^\s*SELECT\s+(?:DISTINCT\s+)?TOP\b", RegexOptions.IgnoreCase))
            {
                normalized = Regex.Replace(normalized, @"^\s*SELECT\s+(DISTINCT\s+)?", $"SELECT $1TOP {limitMatch.Groups["n"].Value} ", RegexOptions.IgnoreCase);
            }
        }

        // 1. Replace 3-part column references [Schema].[Table].[Column] with 2-part [Table].[Column]
        normalized = Regex.Replace(
            normalized,
            @"\[(?<schema>\w+)\]\.\[(?<table>\w+)\]\.\[(?<col>\w+)\]|\[(?<schema>\w+)\]\.\[(?<table>\w+)\]\.(?<col>\w+)",
            "[${table}].[${col}]",
            RegexOptions.IgnoreCase);

        // 2. Dynamically fix schema & table names after FROM or JOIN
        normalized = Regex.Replace(
            normalized,
            @"\b(FROM|JOIN)\s+(?:(?:\[(?<schema>\w+)\]|(?<schema>\w+))\s*\.\s*)?(?:\[(?<table>\w+)\]|(?<table>\w+))",
            match =>
            {
                var keyword = match.Groups[1].Value;
                var tableName = match.Groups["table"].Value;

                if (_tableSchemaMap.TryGetValue(tableName, out var trueSchema))
                {
                    return $"{keyword} [{trueSchema}].[{tableName}]";
                }

                var closestTable = FindClosestTableName(tableName);
                if (closestTable != null && _tableSchemaMap.TryGetValue(closestTable, out var closestSchema))
                {
                    return $"{keyword} [{closestSchema}].[{closestTable}]";
                }

                return match.Value;
            },
            RegexOptions.IgnoreCase);

        // 3. Replace COUNT(DISTINCT col) or COUNT(col) with COUNT(*) so NULL columns (like PosNumber) never return 0.
        //    Not with JOINs: there COUNT(DISTINCT x) is what avoids counting the same record once per joined row.
        if (!Regex.IsMatch(normalized, @"\bJOIN\b", RegexOptions.IgnoreCase))
        {
            normalized = Regex.Replace(
                normalized,
                @"\bCOUNT\s*\(\s*(?:DISTINCT\s+)?(?:\[?\w+\]?\.)?\[?\w+\]?\s*\)",
                "COUNT(*)",
                RegexOptions.IgnoreCase);
        }

        // 4. Strip bogus container filters (e.g. WHERE Name LIKE N'%مشروع%' or '%سيستم%')
        normalized = Regex.Replace(
            normalized,
            @"\s+\bWHERE\s+(?:\[?\w+\]?\.)?\[?\w+\]?\s+(?:LIKE|=)\s*N?'%?(?:مشروع|المشروع|سيستم|السيستم|نظام|النظام|project|system)%?'(?:\s*;)?\s*$",
            "",
            RegexOptions.IgnoreCase);

        normalized = Regex.Replace(
            normalized,
            @"\s+\bAND\s+(?:\[?\w+\]?\.)?\[?\w+\]?\s+(?:LIKE|=)\s*N?'%?(?:مشروع|المشروع|سيستم|السيستم|نظام|النظام|project|system)%?'",
            "",
            RegexOptions.IgnoreCase);

        // 5. Universal Foreign-Key & Bridge-Table Value Filter Auto-Correction:
        // If the LLM filtered mainTable.Name LIKE N'%<value>%', but <value> actually lives in a Foreign-Key-referenced table (e.g. Locations, Categories, Warehouses),
        // automatically rewrite the condition to [<ForeignKeyColumn>] = <MatchedEntityId> (and switch to BridgeTable if needed)!
        // Only for single-SELECT queries: with subqueries these rewrites would replace EVERY "FROM" in the
        // statement (inner and outer) with one bridge table and break a correct query.
        var fromMatch = Regex.Match(normalized, @"\bFROM\s+\[(?<schema>\w+)\]\.\[(?<table>\w+)\]", RegexOptions.IgnoreCase);
        bool isSingleSelect = Regex.Matches(normalized, @"\bSELECT\b", RegexOptions.IgnoreCase).Count == 1;
        if (fromMatch.Success &&
            isSingleSelect &&
            _tableEntityValuesMap != null &&
            _tableForeignKeysMap != null)
        {
            var mainTable = fromMatch.Groups["table"].Value;
            _tableEntityValuesMap.TryGetValue(mainTable, out var mainTableEntities);
            _tableForeignKeysMap.TryGetValue(mainTable, out var mainTableFks);
            string? bridgeTableReplacement = null;

            normalized = Regex.Replace(
                normalized,
                @"(?:\[?\w+\]?\.)?\[?(?<col>\w*Name\w*|Title)\]?\s+(?:LIKE|=)\s*N?'%?(?<val>[^'%]+)%?'",
                match =>
                {
                    var rawVal = match.Groups["val"].Value.Trim();
                    var normVal = NormalizeArabicText(rawVal);
                    if (normVal.Length < 3)
                        return match.Value;

                    // If the value actually exists in the main table itself, keep it!
                    if (mainTableEntities != null &&
                        mainTableEntities.Any(e => e.NormalizedName.Contains(normVal, StringComparison.OrdinalIgnoreCase) ||
                                                   normVal.Contains(e.NormalizedName, StringComparison.OrdinalIgnoreCase)))
                    {
                        return match.Value;
                    }

                    // Check exact match across ALL tables first, then fallback to substring match
                    foreach (bool exactOnly in new[] { true, false })
                    {
                        // A) Check if the value exists in any table directly referenced by mainTable's Foreign Keys!
                        if (mainTableFks != null)
                        {
                            foreach (var fk in mainTableFks)
                            {
                                if (_tableEntityValuesMap.TryGetValue(fk.ReferencedTable, out var refEntities))
                                {
                                    var matchedEntity = FindMatchingEntity(refEntities, normVal, exactOnly);
                                    if (matchedEntity != null && !string.IsNullOrWhiteSpace(matchedEntity.Id))
                                    {
                                        return int.TryParse(matchedEntity.Id, out _)
                                            ? $"[{fk.ParentColumn}] = {matchedEntity.Id}"
                                            : $"[{fk.ParentColumn}] = N'{matchedEntity.Id}'";
                                    }
                                }
                            }
                        }

                        // B) Check if the value exists in a table connected to mainTable via a Bridge/Junction Table!
                        foreach (var (refTable, refEntities) in _tableEntityValuesMap)
                        {
                            var matchedEntity = FindMatchingEntity(refEntities, normVal, exactOnly);
                            if (matchedEntity == null || string.IsNullOrWhiteSpace(matchedEntity.Id))
                                continue;

                            foreach (var (candidateBridge, bridgeFks) in _tableForeignKeysMap)
                            {
                                bool linksToMain = bridgeFks.Any(f => f.ReferencedTable.Equals(mainTable, StringComparison.OrdinalIgnoreCase));
                                var fkToRef = bridgeFks.FirstOrDefault(f => f.ReferencedTable.Equals(refTable, StringComparison.OrdinalIgnoreCase));
                                if (linksToMain && fkToRef != null)
                                {
                                    bridgeTableReplacement = candidateBridge;
                                    return int.TryParse(matchedEntity.Id, out _)
                                        ? $"[{fkToRef.ParentColumn}] = {matchedEntity.Id}"
                                        : $"[{fkToRef.ParentColumn}] = N'{matchedEntity.Id}'";
                                }
                            }
                        }
                    }

                    return match.Value;
                },
                RegexOptions.IgnoreCase);

            if (bridgeTableReplacement != null &&
                !normalized.Contains("JOIN", StringComparison.OrdinalIgnoreCase) &&
                _tableSchemaMap.TryGetValue(bridgeTableReplacement, out var bridgeSchema))
            {
                normalized = Regex.Replace(
                    normalized,
                    @"\bFROM\s+\[\w+\]\.\[\w+\]",
                    $"FROM [{bridgeSchema}].[{bridgeTableReplacement}]",
                    RegexOptions.IgnoreCase);
            }

            // C) If the query filters by a column (e.g. WHERE [WarehouseId] = 32) that doesn't exist on mainTable,
            // but exists on a Bridge Table linking mainTable, automatically switch FROM to that Bridge Table!
            if (!normalized.Contains("JOIN", StringComparison.OrdinalIgnoreCase) &&
                _tableColumnsMap != null &&
                _tableColumnsMap.TryGetValue(mainTable, out var mainCols))
            {
                var whereColMatch = Regex.Match(normalized, @"\bWHERE\s+.*?\[?(?<fkCol>\w+Id)\]?\s*=", RegexOptions.IgnoreCase);
                if (whereColMatch.Success)
                {
                    var fkCol = whereColMatch.Groups["fkCol"].Value;
                    if (!mainCols.Contains(fkCol))
                    {
                        var bridgeEntry = _tableForeignKeysMap.FirstOrDefault(kvp =>
                            kvp.Value.Any(f => f.ReferencedTable.Equals(mainTable, StringComparison.OrdinalIgnoreCase)) &&
                            kvp.Value.Any(f => f.ParentColumn.Equals(fkCol, StringComparison.OrdinalIgnoreCase)));

                        if (!string.IsNullOrEmpty(bridgeEntry.Key) &&
                            _tableSchemaMap.TryGetValue(bridgeEntry.Key, out var bSchema))
                        {
                            normalized = Regex.Replace(
                                normalized,
                                @"\bFROM\s+\[\w+\]\.\[\w+\]",
                                $"FROM [{bSchema}].[{bridgeEntry.Key}]",
                                RegexOptions.IgnoreCase);
                        }
                    }
                }
            }
        }

        // 6. Dynamically fix guessed PK names (e.g., [Table].[TableId]) using the table's actual discovered Primary Key
        if (_tableColumnsMap != null && _tablePrimaryKeyMap != null)
        {
            normalized = Regex.Replace(
                normalized,
                @"\[?(?<table>\w+)\]?\.\[?(?<col>\w+Id)\]?",
                match =>
                {
                    var table = match.Groups["table"].Value;
                    var col = match.Groups["col"].Value;

                    if (_tableColumnsMap.TryGetValue(table, out var validCols) &&
                        !validCols.Contains(col) &&
                        _tablePrimaryKeyMap.TryGetValue(table, out var actualPk))
                    {
                        return $"[{table}].[{actualPk}]";
                    }

                    return match.Value;
                },
                RegexOptions.IgnoreCase);
        }

        // 7. Replace hallucinated pretraining-cutoff date ranges (e.g. BETWEEN '2023-10-01' AND '2023-10-31') with live T-SQL relative dates
        normalized = Regex.Replace(
            normalized,
            @"\bBETWEEN\s+N?'202[0-5]-\d{2}-\d{2}'\s+AND\s+N?'202[0-5]-\d{2}-\d{2}'",
            ">= DATEADD(DAY, -7, GETDATE())",
            RegexOptions.IgnoreCase);

        // 8. Universal Unbound-Alias & Invalid-Column Auto-Healer across ANY database schema:
        //    Inspects the tables in FROM/JOIN and repairs unbound aliases ("t.Col") and slightly misnamed columns
        //    ("[Name]" -> "[FullName]" / "[PatientName]", "[Date]" -> "[OrderDate]", "[Amount]" -> "[TotalAmount]", etc.)
        normalized = AutoHealAliasesAndColumnsAgainstSchema(normalized);

        return normalized;
    }

    /// <summary>
    /// Universal schema-driven SQL healer that works on ANY connected database without hardcoding table/column names:
    ///   1. Binds or strips any unbound table alias ("The multi-part identifier 't.Col' could not be bound").
    ///   2. Maps any non-existent column on a table to the closest real column on that table by name or semantic type
    ///      (name/title column, money/numeric column inside SUM/AVG, date column in date comparisons, or summary columns).
    /// </summary>
    private string AutoHealAliasesAndColumnsAgainstSchema(string sql)
    {
        if (_tableColumnsMap == null || _tableColumnTypesMap == null)
            return sql;

        var tableRefs = new List<(string Table, string? Alias)>();
        foreach (Match m in Regex.Matches(
                     sql,
                     @"\b(?:FROM|JOIN)\s+\[(?<schema>\w+)\]\.\[(?<table>\w+)\](?:\s+(?:AS\s+)?(?<alias>(?!(?:WHERE|JOIN|INNER|LEFT|RIGHT|FULL|CROSS|ON|GROUP|ORDER|HAVING|UNION)\b)[A-Za-z_]\w*))?",
                     RegexOptions.IgnoreCase))
        {
            var tbl = m.Groups["table"].Value;
            var alias = m.Groups["alias"].Success ? m.Groups["alias"].Value : null;
            if (_tableColumnsMap.ContainsKey(tbl))
                tableRefs.Add((tbl, alias));
        }

        if (tableRefs.Count == 0)
            return sql;

        bool isSingleTable = tableRefs.Count == 1 && !Regex.IsMatch(sql, @"\bJOIN\b", RegexOptions.IgnoreCase);
        var mainTable = tableRefs[0].Table;
        var mainCols = _tableColumnsMap[mainTable];

        // A) If it's a single-table query and FROM has no alias, but the query uses "t.[Col]" / "s.[Col]", either bind or strip the alias
        if (isSingleTable && tableRefs[0].Alias == null)
        {
            sql = Regex.Replace(
                sql,
                @"\b(?<q>(?!(?:DATEADD|DATEDIFF|CAST|CONVERT)\b)[A-Za-z_]\w*)\.\[(?<col>\w+)\]",
                m =>
                {
                    var q = m.Groups["q"].Value;
                    var col = m.Groups["col"].Value;
                    return q.Equals(mainTable, StringComparison.OrdinalIgnoreCase) ? m.Value : $"[{col}]";
                },
                RegexOptions.IgnoreCase);
        }

        // B) If the query selects a generic identifier ([Name], [Code], [Title], [Number], [Description]) as the sole SELECT column
        //    on a table that does NOT have that column: replace with its display column, or its summary columns (amount + date)
        var soleSelectMatch = Regex.Match(
            sql,
            @"^\s*SELECT\s+(?:DISTINCT\s+)?(?:TOP\s+\d+\s+)?(?<q>\b\w+\.)?\[(?<col>Name|Code|Title|Number|No|Description|Details)\]\s+FROM\b",
            RegexOptions.IgnoreCase);
        if (soleSelectMatch.Success && !mainCols.Contains(soleSelectMatch.Groups["col"].Value))
        {
            var missingSelectCol = soleSelectMatch.Groups["col"].Value;
            var displayCol = GetTableDisplayColumn(mainTable);
            sql = Regex.Replace(
                sql,
                $@"(?<q>\b\w+\.)?\[{Regex.Escape(missingSelectCol)}\]",
                m =>
                {
                    var q = m.Groups["q"].Value;
                    if (displayCol != null)
                        return $"{q}[{displayCol}]";

                    var summaryCols = GetFallbackSummaryColumns(mainCols);
                    return summaryCols.Count > 0
                        ? string.Join(", ", summaryCols.Select(c => $"{q}[{c}]"))
                        : $"{q}*";
                },
                RegexOptions.IgnoreCase);
        }

        // C) Universal column name auto-resolution on single-table queries: if ANY bracketed [Col] does not exist on mainTable
        //    (and isn't a table/schema name or SELECT alias), map it to the closest real column on mainTable (never leave an invalid column)!
        if (isSingleTable && _tableColumnTypesMap.TryGetValue(mainTable, out var colTypes))
        {
            var selectAliases = Regex.Matches(sql, @"\bAS\s+\[?(?<alias>\w+)\]?", RegexOptions.IgnoreCase)
                .Select(m => m.Groups["alias"].Value)
                .ToHashSet(StringComparer.OrdinalIgnoreCase);

            sql = Regex.Replace(
                sql,
                @"(?<!\b(?:FROM|JOIN)\s+(?:\[\w+\]\.)?)(?<!\bAS\s+)\[(?<col>\w+)\](?!\s*\.\s*\[)",
                m =>
                {
                    var col = m.Groups["col"].Value;
                    if (mainCols.Contains(col) ||
                        selectAliases.Contains(col) ||
                        col.Equals(mainTable, StringComparison.OrdinalIgnoreCase) ||
                        (_tableSchemaMap != null && _tableSchemaMap.Values.Contains(col, StringComparer.OrdinalIgnoreCase)) ||
                        (_tableSchemaMap != null && _tableSchemaMap.ContainsKey(col)))
                    {
                        return m.Value;
                    }

                    var replacement = FindBestReplacementColumn(col, mainTable, mainCols, colTypes, sql, m.Index);
                    return replacement != null ? $"[{replacement}]" : m.Value;
                },
                RegexOptions.IgnoreCase);
        }

        return sql;
    }

    private string? FindBestReplacementColumn(
        string missingCol,
        string tableName,
        HashSet<string> tableCols,
        Dictionary<string, string> colTypes,
        string fullSql,
        int matchIndex)
    {
        // 1. Substring / suffix match against both raw column names and abbreviation-expanded column names
        //    (e.g. "Name" -> "PatientName" / "CUST_NM", "Date" -> "OrderDate" / "INV_DT", "Price" -> "UnitPrice" / "PRD_PRC", "Amount" -> "TRX_AMT")
        var expandedMissing = ExpandIdentifierAbbreviations(missingCol);
        var substringMatch = tableCols
            .Where(c => !c.EndsWith("Id", StringComparison.OrdinalIgnoreCase))
            .Select(c => (Col: c, Exp: ExpandIdentifierAbbreviations(c)))
            .Where(x => x.Col.EndsWith(missingCol, StringComparison.OrdinalIgnoreCase) ||
                        x.Col.StartsWith(missingCol, StringComparison.OrdinalIgnoreCase) ||
                        missingCol.EndsWith(x.Col, StringComparison.OrdinalIgnoreCase) ||
                        x.Exp.EndsWith(expandedMissing, StringComparison.OrdinalIgnoreCase) ||
                        x.Exp.StartsWith(expandedMissing, StringComparison.OrdinalIgnoreCase) ||
                        expandedMissing.EndsWith(x.Exp, StringComparison.OrdinalIgnoreCase))
            .OrderBy(x => x.Col.Length)
            .Select(x => x.Col)
            .FirstOrDefault();
        if (substringMatch != null)
            return substringMatch;

        // 1b. Code / Number / Reference synonym group ("Code" <-> "PurchaseOrderNo" / "SaleNo" / "InvoiceNo" / "BatchNumber")
        if (Regex.IsMatch(expandedMissing, @"(?:Code|Number|No|Ref|Reference|Key)", RegexOptions.IgnoreCase))
        {
            var codeCol = tableCols.FirstOrDefault(c =>
                !c.EndsWith("Id", StringComparison.OrdinalIgnoreCase) &&
                Regex.IsMatch(ExpandIdentifierAbbreviations(c), @"(?:No|Number|Code|Ref|Reference)$", RegexOptions.IgnoreCase));
            if (codeCol != null)
                return codeCol;
        }

        // 2. Context-based semantic type match: inside SUM(...) or AVG(...) -> primary numeric/money column (even if abbreviated like TRX_AMT or CUST_BAL)
        var before = fullSql[..matchIndex];
        if (Regex.IsMatch(before, @"\b(?:SUM|AVG)\s*\(\s*(?:\w+\.)?$", RegexOptions.IgnoreCase) ||
            Regex.IsMatch(expandedMissing, @"(?:Amount|Price|Total|Cost|Fee|Salary|Value|Balance)", RegexOptions.IgnoreCase))
        {
            var numCol = tableCols.FirstOrDefault(c =>
                colTypes.GetValueOrDefault(c) == "num" &&
                Regex.IsMatch(ExpandIdentifierAbbreviations(c), @"(?:Total|Amount|Price|Cost|Fee|Salary|Net|Value|Balance)", RegexOptions.IgnoreCase))
                ?? tableCols.FirstOrDefault(c => colTypes.GetValueOrDefault(c) == "num");
            if (numCol != null)
                return numCol;
        }

        // 3. Date / ORDER BY context (compared with DATEADD / GETDATE, in ORDER BY, or named *Date* / *Dt* / *At*) -> primary date column
        var after = fullSql[matchIndex..];
        bool isOrderBy = Regex.IsMatch(before, @"\bORDER\s+BY\s+(?:\w+\.)?$", RegexOptions.IgnoreCase);
        if (isOrderBy ||
            Regex.IsMatch(expandedMissing, @"(?:Date|Time|Created|At|Day|Month|Year)", RegexOptions.IgnoreCase) ||
            Regex.IsMatch(after, @"^\]\s*(?:>=|<=|>|<|BETWEEN)\s*(?:DATEADD|GETDATE|CAST)", RegexOptions.IgnoreCase))
        {
            var dateCol = tableCols.FirstOrDefault(c =>
                colTypes.GetValueOrDefault(c) == "date" &&
                !Regex.IsMatch(ExpandIdentifierAbbreviations(c), @"(?:Failed|Cancelled|Deleted)", RegexOptions.IgnoreCase))
                ?? tableCols.FirstOrDefault(c => colTypes.GetValueOrDefault(c) == "date");
            if (dateCol != null)
                return dateCol;

            if (isOrderBy && _tablePrimaryKeyMap != null && _tablePrimaryKeyMap.TryGetValue(tableName, out var pkForOrder))
                return pkForOrder;
        }

        // 4. Close Levenshtein edit distance (typos in column name)
        var fuzzy = tableCols
            .Select(c => (Col: c, Dist: ComputeLevenshteinDistance(missingCol.ToLowerInvariant(), c.ToLowerInvariant())))
            .Where(x => x.Dist <= 2 && missingCol.Length >= 4)
            .OrderBy(x => x.Dist)
            .FirstOrDefault();
        if (fuzzy.Col != null)
            return fuzzy.Col;

        // 5. Final safety net: never leave a non-existent column in SELECT to crash SQL Server!
        return GetTableDisplayColumn(tableName)
            ?? GetFallbackSummaryColumns(tableCols).FirstOrDefault()
            ?? (_tablePrimaryKeyMap != null && _tablePrimaryKeyMap.TryGetValue(tableName, out var pk) ? pk : tableCols.FirstOrDefault());
    }

    private static List<string> GetFallbackSummaryColumns(HashSet<string> tableCols)
    {
        var chosen = new List<string>();
        string? Pick(params string[] patterns) =>
            patterns.Select(p => tableCols.FirstOrDefault(c => c.Equals(p, StringComparison.OrdinalIgnoreCase))
                              ?? tableCols.FirstOrDefault(c => c.Contains(p, StringComparison.OrdinalIgnoreCase)))
                    .FirstOrDefault(c => c != null);

        if (Pick("TotalAmount", "TotalPrice", "Amount", "Price", "Total", "Value", "Quantity") is { } amountCol)
            chosen.Add(amountCol);
        if (Pick("TransactionDate", "SaleDate", "InvoiceDate", "OrderDate", "Date", "ReceivedAt", "PaidAt") is { } dateCol &&
            !chosen.Contains(dateCol, StringComparer.OrdinalIgnoreCase))
            chosen.Add(dateCol);
        if (chosen.Count == 0 && Pick("SaleNo", "InvoiceNo", "OrderNo", "Code", "Number", "Reference") is { } codeCol)
            chosen.Add(codeCol);

        return chosen;
    }

    /// <summary>
    /// When a follow-up question asks about the rows of a previous filtered query ("ممكن تقولي إيه هي المبيعات دي؟"
    /// after "عايز أعرف إجمالي المبيعات خلال هذا الأسبوع"), preserves the previous query's WHERE filter on the same table
    /// if the small LLM dropped it or replaced it with a bogus IN-subquery.
    /// </summary>
    public string EnsureFollowUpPreservesWhereFilter(string currentSql, string previousSql, string userQuestion)
    {
        if (string.IsNullOrWhiteSpace(currentSql) || string.IsNullOrWhiteSpace(previousSql))
            return currentSql;

        // Only when the user points back at "these/those" records ("دي", "دول", "ده", "منهم", "فيهم")
        if (!Regex.IsMatch(userQuestion, @"\b(?:دي|دول|ده|دا|منهم|منها|فيهم|فيها|بتوعهم|بتوعها)\b", RegexOptions.IgnoreCase))
            return currentSql;

        var prevMatch = Regex.Match(
            previousSql,
            @"\bFROM\s+\[(?<schema>\w+)\]\.\[(?<table>\w+)\](?:\s+(?:AS\s+)?(?!(?:WHERE|JOIN|GROUP|ORDER|HAVING)\b)\w+)?\s+WHERE\s+(?<where>.+?)(?=\s+(?:GROUP\s+BY|ORDER\s+BY|HAVING)\b|\s*;?\s*$)",
            RegexOptions.IgnoreCase | RegexOptions.Singleline);
        if (!prevMatch.Success)
            return currentSql;

        var prevTable = prevMatch.Groups["table"].Value;
        var prevWhere = Regex.Replace(prevMatch.Groups["where"].Value.Trim(), @"\b[A-Za-z_]\w*\.\[", "[");

        var currFromMatch = Regex.Match(
            currentSql,
            @"^(?<head>\s*SELECT\s+.+?\s+FROM\s+\[(?<schema>\w+)\]\.\[(?<table>\w+)\](?:\s+(?:AS\s+)?(?<alias>(?!(?:WHERE|JOIN|GROUP|ORDER|HAVING)\b)[A-Za-z_]\w*))?)(?<tail>\s+WHERE\s+.+?$|\s*$)",
            RegexOptions.IgnoreCase | RegexOptions.Singleline);
        if (!currFromMatch.Success || !currFromMatch.Groups["table"].Value.Equals(prevTable, StringComparison.OrdinalIgnoreCase))
            return currentSql;

        var tail = currFromMatch.Groups["tail"].Value;
        // Replace if the LLM omitted WHERE or hallucinated a bogus "WHERE t.[Id] IN (SELECT ...)"
        if (string.IsNullOrWhiteSpace(tail) ||
            Regex.IsMatch(tail, @"\bIN\s*\(\s*SELECT\b|\bBETWEEN\s+N?'202[0-5]-", RegexOptions.IgnoreCase))
        {
            var alias = currFromMatch.Groups["alias"].Value;
            var qualifiedWhere = !string.IsNullOrWhiteSpace(alias)
                ? Regex.Replace(prevWhere, @"(?<![.\w\]])\[(?<col>\w+)\]", $"{alias}.[${{col}}]")
                : prevWhere;
            return $"{currFromMatch.Groups["head"].Value} WHERE {qualifiedWhere}";
        }

        return currentSql;
    }

    /// <summary>
    /// Guards against small LLMs inverting [FailedAt] IS NULL vs IS NOT NULL when the user asks for
    /// completed/successful records ("المبيعات التي تمت، ليس فشلت" -> [FailedAt] IS NULL) vs failed ones.
    /// </summary>
    public string EnsureCompletionStatusFilterMatchesIntent(string sql, string userQuestion)
    {
        if (string.IsNullOrWhiteSpace(sql) || string.IsNullOrWhiteSpace(userQuestion))
            return sql;

        bool wantsCompleted = Regex.IsMatch(
            userQuestion,
            @"\b(?:تمت|نجحت|الناجح[ةه]|ناجح[ةه]|المدفوع[ةه]|مدفوع[ةه]|المكتمل[ةه]|مكتمل[ةه]|مفشلتش|لم\s+تفشل)\b|(?:ليس|ليست|مش|غير)\s+(?:التي\s+|اللي\s+)?(?:فشلت|تفشل|فاشل[ةه])",
            RegexOptions.IgnoreCase);

        bool wantsFailed = !wantsCompleted && Regex.IsMatch(
            userQuestion,
            @"\b(?:فشلت|تفشل|الفاشل[ةه]|فاشل[ةه])\b",
            RegexOptions.IgnoreCase);

        // 0. If the main table has a numeric code mapping in database-notes-<DB>.txt (e.g. [Purchasing].[PurchaseOrders].[Status]: 1=جديد, 4=مستلم بالكامل),
        //    match the user's Arabic words against the table's code meanings and fix any wrong "[Status] = N" value automatically!
        var fromMatch = Regex.Match(sql, @"\bFROM\s+\[\w+\]\.\[(?<table>\w+)\]", RegexOptions.IgnoreCase);
        if (fromMatch.Success && _numericCodeMappingsMap != null)
        {
            var mainTable = fromMatch.Groups["table"].Value;
            var normQuestion = NormalizeArabicText(userQuestion);

            foreach (var (tableCol, codeMap) in _numericCodeMappingsMap)
            {
                if (!tableCol.StartsWith(mainTable + ".", StringComparison.OrdinalIgnoreCase))
                    continue;

                var colName = tableCol[(mainTable.Length + 1)..];
                string? matchedCode = null;
                int bestOverlap = 0;

                foreach (var (code, meaning) in codeMap)
                {
                    var meaningWords = NormalizeArabicText(meaning)
                        .Split([' ', '/', '(', ')', '،', ','], StringSplitOptions.RemoveEmptyEntries)
                        .Where(w => w.Length >= 3 && w is not ("عمليه" or "كود" or "حاله" or "نوع" or "امر"))
                        .ToArray();

                    int hits = meaningWords.Count(mw =>
                    {
                        var stem = mw.TrimEnd('ه', 'ت', 'ن', 'ي');
                        return stem.Length >= 3 && normQuestion.Contains(stem, StringComparison.OrdinalIgnoreCase);
                    });

                    if (hits > bestOverlap)
                    {
                        bestOverlap = hits;
                        matchedCode = code;
                    }
                }

                if (matchedCode != null)
                {
                    // If the query already has "[Col] = <wrongNumber>", fix it to the matched code
                    if (Regex.IsMatch(sql, $@"\[?{Regex.Escape(colName)}\]?\s*=\s*\d+", RegexOptions.IgnoreCase))
                    {
                        sql = Regex.Replace(
                            sql,
                            $@"(\[?{Regex.Escape(colName)}\]?\s*=\s*)\d+",
                            $"${{1}}{matchedCode}",
                            RegexOptions.IgnoreCase);
                        return sql;
                    }
                }
            }
        }

        if (wantsCompleted)
        {
            sql = Regex.Replace(sql, @"(\[?(?:Failed|Cancelled|Canceled|Rejected|Deleted)At\]?\s+IS)\s+NOT\s+NULL\b", "$1 NULL", RegexOptions.IgnoreCase);
            sql = Regex.Replace(sql, @"(\[?(?:Paid|Completed|Approved|Confirmed|Delivered)At\]?\s+IS)\s+NULL\b", "$1 NOT NULL", RegexOptions.IgnoreCase);
            sql = Regex.Replace(sql, @"(\[?Is(?:Failed|Cancelled|Canceled|Rejected|Deleted)\]?\s*=\s*)1\b", "${1}0", RegexOptions.IgnoreCase);
            sql = Regex.Replace(sql, @"(\[?Is(?:Paid|Completed|Active|Approved|Confirmed)\]?\s*=\s*)0\b", "${1}1", RegexOptions.IgnoreCase);
        }
        else if (wantsFailed)
        {
            sql = Regex.Replace(sql, @"(\[?(?:Failed|Cancelled|Canceled|Rejected)At\]?\s+IS)\s+NULL\b", "$1 NOT NULL", RegexOptions.IgnoreCase);
            sql = Regex.Replace(sql, @"(\[?Is(?:Failed|Cancelled|Canceled|Rejected)\]?\s*=\s*)0\b", "${1}1", RegexOptions.IgnoreCase);
        }
        else if (!Regex.IsMatch(userQuestion, @"\b(?:حال[ةه]|حالته|حالتها|نشط[ةه]?|شغال[ةه]?|مفعل[ةه]?|ملغي[ةه]?|معلق[ةه]?|قيد|status|active)\b", RegexOptions.IgnoreCase))
        {
            // When the user did NOT ask for a status filter (e.g. "عايز أعرف آخر عملية مشتريات"),
            // strip hallucinated "WHERE [Status] = 1" that would otherwise filter out rows whose status enum is 4, 200, etc.
            sql = Regex.Replace(sql, @"\s+\bWHERE\s+(?:\w+\.)?\[?Status\]?\s*=\s*\d+(?=\s+ORDER\s+BY\b|\s+GROUP\s+BY\b|\s*;?\s*$)", "", RegexOptions.IgnoreCase);
            sql = Regex.Replace(sql, @"\s+\bAND\s+(?:\w+\.)?\[?Status\]?\s*=\s*\d+", "", RegexOptions.IgnoreCase);
        }

        return sql;
    }

    private static EntityValueItem? FindMatchingEntity(List<EntityValueItem> entities, string normVal, bool exactOnly = false)
    {
        if (exactOnly)
        {
            return entities.FirstOrDefault(e =>
                e.NormalizedName.Equals(normVal, StringComparison.OrdinalIgnoreCase));
        }

        return entities.FirstOrDefault(e =>
            e.NormalizedName.Equals(normVal, StringComparison.OrdinalIgnoreCase) ||
            e.NormalizedName.Contains(normVal, StringComparison.OrdinalIgnoreCase) ||
            (e.NormalizedName.Length >= 4 && normVal.Contains(e.NormalizedName, StringComparison.OrdinalIgnoreCase)));
    }

    private string? FindClosestTableName(string candidate)
    {
        if (_tableSchemaMap == null || string.IsNullOrWhiteSpace(candidate))
            return null;

        string? bestMatch = null;
        int bestDistance = int.MaxValue;

        foreach (var existingTable in _tableSchemaMap.Keys)
        {
            int dist = ComputeLevenshteinDistance(candidate.ToLowerInvariant(), existingTable.ToLowerInvariant());
            if (dist < bestDistance)
            {
                bestDistance = dist;
                bestMatch = existingTable;
            }
        }

        return bestDistance <= 2 && candidate.Length >= 5 ? bestMatch : null;
    }

    private static int ComputeLevenshteinDistance(string s, string t)
    {
        int n = s.Length;
        int m = t.Length;
        var d = new int[n + 1, m + 1];

        for (int i = 0; i <= n; i++) d[i, 0] = i;
        for (int j = 0; j <= m; j++) d[0, j] = j;

        for (int i = 1; i <= n; i++)
        {
            for (int j = 1; j <= m; j++)
            {
                int cost = s[i - 1] == t[j - 1] ? 0 : 1;
                d[i, j] = Math.Min(
                    Math.Min(d[i - 1, j] + 1, d[i, j - 1] + 1),
                    d[i - 1, j - 1] + cost);
            }
        }

        return d[n, m];
    }

    private sealed class SchemaColumnInfo
    {
        public string TableSchema { get; set; } = string.Empty;
        public string TableName { get; set; } = string.Empty;
        public string ColumnName { get; set; } = string.Empty;
        public string DataType { get; set; } = string.Empty;
        public bool IsPrimaryKey { get; set; }
        public string? Description { get; set; }
    }

    private sealed class ForeignKeyInfo
    {
        public string ParentSchema { get; set; } = string.Empty;
        public string ParentTable { get; set; } = string.Empty;
        public string ParentColumn { get; set; } = string.Empty;
        public string ReferencedSchema { get; set; } = string.Empty;
        public string ReferencedTable { get; set; } = string.Empty;
        public string ReferencedColumn { get; set; } = string.Empty;
    }

    private sealed record EntityValueItem(string Id, string Name, string NormalizedName, string ColumnName);
}
