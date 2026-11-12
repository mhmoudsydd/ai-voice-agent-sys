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
    private Dictionary<string, string>? _tablePrimaryKeyMap;
    private Dictionary<string, List<ForeignKeyInfo>>? _tableForeignKeysMap;
    private Dictionary<string, List<EntityValueItem>>? _tableEntityValuesMap;
    private Dictionary<string, string>? _formattedTableLines;
    private Dictionary<string, string>? _tableSampleDataMap;
    private string? _allTablesDirectoryLine;
    private string? _cachedSchema;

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

    // Broad universal Arabic <-> English stem hints across domains (Restaurant, Clinic, ERP, Retail, HR, etc.)
    private static readonly (string[] ArabicTerms, string[] EnglishTerms)[] UniversalDomainHints =
    [
        (["مكن", "مكين", "ماكين", "مكائن", "آلات", "الات", "أجهزة"], ["machine", "device", "equipment", "tray", "slot"]),
        (["منتج", "بضاع", "صنف", "أصناف", "اصناف", "سلع", "وجب", "أكل", "اكل", "مشروب", "منيو", "طبق", "أطباق"], ["product", "item", "good", "menu", "dish", "meal", "food", "drink", "beverage", "catalog"]),
        (["مبيع", "بيع", "فاتور", "فواتير", "إيراد", "فلوس", "طلب", "طلبات", "اوردر", "أوردر", "شيك"], ["sale", "order", "invoice", "transaction", "payment", "revenue", "receipt", "bill", "check"]),
        (["ترابيز", "طاول", "حجز", "حجوز", "صالة", "ركن"], ["table", "dining", "reservation", "booking", "seat", "hall"]),
        (["مطبخ", "شيف", "تحضير", "وصف", "مكون", "إضاف"], ["kitchen", "chef", "recipe", "ingredient", "addon", "modifier", "prep"]),
        (["دكتور", "طبيب", "أطباء", "مريض", "مرضى", "كشف", "عياد", "روشت", "تحليل", "موعد", "مواعيد"], ["doctor", "physician", "patient", "clinic", "appointment", "visit", "prescription", "medical", "lab"]),
        (["مخزن", "مخازن", "مخزون", "مستودع", "مستودعات", "جرد", "كمي", "رصيد", "تحويل"], ["warehouse", "inventory", "stock", "store", "batch", "transfer"]),
        (["موظف", "عامل", "عمال", "مندوب", "مستخدم", "يوزر", "كاشير", "طيار", "دليفري", "سائق"], ["employee", "staff", "worker", "user", "cashier", "driver", "delivery", "waiter", "member", "account"]),
        (["مورد", "شراء", "مشتري", "توريد"], ["supplier", "vendor", "purchase", "procurement"]),
        (["سعر", "أسعار", "اسعار", "تكلف", "خصم", "عرض", "عروض", "كوبون"], ["price", "pricing", "cost", "rate", "discount", "offer", "promo", "coupon", "tariff"]),
        (["عميل", "عملاء", "زبون", "زباين", "ضيف", "نزيل", "طالب", "طلاب"], ["customer", "client", "guest", "patient", "student", "member"]),
        (["مكان", "أماكن", "اماكن", "موقع", "مواقع", "فرع", "فروع", "عنوان", "منطق", "مدين", "غرف", "قاع"], ["location", "branch", "address", "site", "region", "city", "area", "room", "zone"]),
        (["رحل", "تعبئ", "زيار", "مهم", "صيان", "توصيل"], ["trip", "refill", "task", "visit", "maintenance", "operation", "delivery"]),
        (["قسم", "أقسام", "فئ", "تصنيف", "نوع", "حال"], ["department", "category", "type", "group", "status", "role"])
    ];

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
        _tablePrimaryKeyMap = null;
        _tableForeignKeysMap = null;
        _tableEntityValuesMap = null;
        _formattedTableLines = null;
        _tableSampleDataMap = null;
        _allTablesDirectoryLine = null;
    }

    public async Task<string> GetDatabaseSchemaAsync()
    {
        if (!string.IsNullOrEmpty(_cachedSchema))
            return _cachedSchema;

        const string schemaQuery = @"
            SELECT 
                c.TABLE_SCHEMA AS TableSchema,
                c.TABLE_NAME AS TableName,
                c.COLUMN_NAME AS ColumnName,
                c.DATA_TYPE AS DataType,
                CASE WHEN pk.COLUMN_NAME IS NOT NULL THEN 1 ELSE 0 END AS IsPrimaryKey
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

            var groupedTables = allColumns.GroupBy(c => c.TableName, StringComparer.OrdinalIgnoreCase).ToList();
            var allTableNamesList = new List<string>(groupedTables.Count);
            var sb = new StringBuilder();

            foreach (var table in groupedTables)
            {
                var first = table.First();
                var fullTableName = $"[{first.TableSchema}].[{first.TableName}]";
                allTableNamesList.Add(fullTableName);

                _tableForeignKeysMap.TryGetValue(first.TableName, out var tableFks);

                var cols = table.Select(c =>
                {
                    if (c.IsPrimaryKey)
                        return $"{c.ColumnName}({c.DataType},PK)";

                    var fk = tableFks?.FirstOrDefault(f => f.ParentColumn.Equals(c.ColumnName, StringComparison.OrdinalIgnoreCase));
                    if (fk != null)
                        return $"{c.ColumnName}({c.DataType},FK->[{fk.ReferencedSchema}].[{fk.ReferencedTable}].{fk.ReferencedColumn})";

                    return $"{c.ColumnName}({c.DataType})";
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
        var nameCol = columns.FirstOrDefault(c =>
            (c.DataType.Contains("char", StringComparison.OrdinalIgnoreCase) ||
             c.DataType.Contains("text", StringComparison.OrdinalIgnoreCase)) &&
            (c.ColumnName.Equals("Name", StringComparison.OrdinalIgnoreCase) ||
             c.ColumnName.Equals("ArName", StringComparison.OrdinalIgnoreCase) ||
             c.ColumnName.Equals("ArabicName", StringComparison.OrdinalIgnoreCase) ||
             c.ColumnName.Equals("Title", StringComparison.OrdinalIgnoreCase) ||
             c.ColumnName.EndsWith("Name", StringComparison.OrdinalIgnoreCase)));

        if (nameCol == null)
            return [];

        try
        {
            var idExpr = !string.IsNullOrWhiteSpace(pkColumnName)
                ? $"CAST([{pkColumnName}] AS nvarchar(64))"
                : "CAST('' AS nvarchar(64))";

            var sql = $"SELECT TOP 250 {idExpr} AS Id, CAST([{nameCol.ColumnName}] AS nvarchar(200)) AS Name FROM [{schemaName}].[{tableName}] WHERE [{nameCol.ColumnName}] IS NOT NULL";
            var rows = await connection.QueryAsync<(string Id, string Name)>(sql);

            return rows
                .Where(r => !string.IsNullOrWhiteSpace(r.Name))
                .Select(r => new EntityValueItem(
                    r.Id?.Trim() ?? string.Empty,
                    r.Name.Trim(),
                    NormalizeArabicText(r.Name),
                    nameCol.ColumnName))
                .ToList();
        }
        catch
        {
            return [];
        }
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
    /// Returns the relevant [Schema].[Table] definitions, Foreign Keys, and exact Database Value Grounding hints.
    /// Works dynamically on ANY database (Restaurant, Clinic, ERP, Vending, etc.) without hardcoding table names.
    /// </summary>
    public async Task<string> GetRelevantSchemaAsync(string userQuestion, int maxTables = 10)
    {
        var fullSchema = await GetDatabaseSchemaAsync();
        if (_formattedTableLines == null || _tableSchemaMap == null)
        {
            return fullSchema;
        }

        var normalizedQuestion = NormalizeArabicText(userQuestion);

        // 1. Check if the user's question mentions any actual entity values stored in the database!
        var matchedEntityHints = new List<string>();
        var valueMatchedTables = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        if (_tableEntityValuesMap != null)
        {
            foreach (var (tableName, entities) in _tableEntityValuesMap)
            {
                foreach (var entity in entities)
                {
                    if (entity.NormalizedName.Length >= 3 &&
                        normalizedQuestion.Contains(entity.NormalizedName, StringComparison.OrdinalIgnoreCase))
                    {
                        valueMatchedTables.Add(tableName);
                        var schemaName = _tableSchemaMap[tableName];

                        var fkRefsToThisTable = _tableForeignKeysMap?
                            .SelectMany(kvp => kvp.Value
                                .Where(fk => fk.ReferencedTable.Equals(tableName, StringComparison.OrdinalIgnoreCase))
                                .Select(fk => $"[{kvp.Key}].[{fk.ParentColumn}] = {entity.Id}"))
                            .Take(4)
                            .ToList() ?? [];

                        var fkHint = fkRefsToThisTable.Count > 0
                            ? $" (to filter related tables, use: {string.Join(" or ", fkRefsToThisTable)})"
                            : string.Empty;

                        matchedEntityHints.Add(
                            $"DB VALUE MATCH: '{entity.Name}' is in [{schemaName}].[{tableName}].[{entity.ColumnName}] with Id = {entity.Id}{fkHint}");
                    }
                }
            }
        }

        var expandedEnglishKeywords = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var (arabicTerms, englishTerms) in UniversalDomainHints)
        {
            if (arabicTerms.Any(ar => userQuestion.Contains(ar, StringComparison.OrdinalIgnoreCase)) ||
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

        var scoredTables = _formattedTableLines.Keys
            .Select(tableName =>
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
                    score += 6;
                if (tableName.Length <= 12)
                    score += 2;

                return (TableName: tableName, Score: score, Line: line);
            })
            .OrderByDescending(x => x.Score)
            .ThenBy(x => x.TableName.Length)
            .ToList();

        bool hasStrongMatch = scoredTables.Count > 0 && scoredTables[0].Score >= 25;
        var topLines = scoredTables
            .Take(hasStrongMatch ? 6 : maxTables)
            .Select(x => x.Line)
            .ToList();

        var resultBuilder = new StringBuilder();
        if (!hasStrongMatch && !string.IsNullOrWhiteSpace(_allTablesDirectoryLine))
        {
            resultBuilder.AppendLine(_allTablesDirectoryLine);
            resultBuilder.AppendLine("Detailed Tables:");
        }

        resultBuilder.AppendLine(string.Join(Environment.NewLine, topLines));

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

        try
        {
            await using var connection = new SqlConnection(_connectionString);
            await connection.OpenAsync();

            var rows = await connection.QueryAsync(normalizedSql);

            return JsonSerializer.Serialize(rows);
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

    private string NormalizeSqlQuery(string sql)
    {
        if (_tableSchemaMap == null || _tableSchemaMap.Count == 0)
            return sql;

        // 0. Ensure every single-quoted string literal containing Arabic characters has the Unicode N'...' prefix
        var normalized = Regex.Replace(
            sql,
            @"(?<![Nn])'(?=[^']*[\p{IsArabic}])",
            "N'");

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

        // 3. Replace COUNT(DISTINCT col) or COUNT(col) with COUNT(*) so NULL columns (like PosNumber) never return 0
        normalized = Regex.Replace(
            normalized,
            @"\bCOUNT\s*\(\s*(?:DISTINCT\s+)?(?:\[?\w+\]?\.)?\[?\w+\]?\s*\)",
            "COUNT(*)",
            RegexOptions.IgnoreCase);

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

        // 5. Universal Foreign-Key Value Filter Auto-Correction:
        // If the LLM filtered mainTable.Name LIKE N'%<value>%', but <value> actually lives in a Foreign-Key-referenced table (e.g. Locations, Categories, Branches, Departments),
        // automatically rewrite the condition to [<ForeignKeyColumn>] = <MatchedEntityId>!
        var fromMatch = Regex.Match(normalized, @"\bFROM\s+\[(?<schema>\w+)\]\.\[(?<table>\w+)\]", RegexOptions.IgnoreCase);
        if (fromMatch.Success &&
            _tableEntityValuesMap != null &&
            _tableForeignKeysMap != null &&
            _tableForeignKeysMap.TryGetValue(fromMatch.Groups["table"].Value, out var mainTableFks))
        {
            var mainTable = fromMatch.Groups["table"].Value;
            _tableEntityValuesMap.TryGetValue(mainTable, out var mainTableEntities);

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

                    // Otherwise, check if the value exists in any table referenced by mainTable's Foreign Keys!
                    foreach (var fk in mainTableFks)
                    {
                        if (_tableEntityValuesMap.TryGetValue(fk.ReferencedTable, out var refEntities))
                        {
                            var matchedEntity = refEntities.FirstOrDefault(e =>
                                e.NormalizedName.Equals(normVal, StringComparison.OrdinalIgnoreCase) ||
                                e.NormalizedName.Contains(normVal, StringComparison.OrdinalIgnoreCase) ||
                                (e.NormalizedName.Length >= 4 && normVal.Contains(e.NormalizedName, StringComparison.OrdinalIgnoreCase)));

                            if (matchedEntity != null && !string.IsNullOrWhiteSpace(matchedEntity.Id))
                            {
                                return int.TryParse(matchedEntity.Id, out _)
                                    ? $"[{fk.ParentColumn}] = {matchedEntity.Id}"
                                    : $"[{fk.ParentColumn}] = N'{matchedEntity.Id}'";
                            }
                        }
                    }

                    return match.Value;
                },
                RegexOptions.IgnoreCase);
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

        return normalized;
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
