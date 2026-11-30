// Copies every Spider SQLite database into SQL Server (LocalDB) as "spider_<db_id>", with tables, data,
// primary keys and foreign keys, so the agent's own DatabaseService can read them exactly like a customer DB.
//
// Usage: SpiderImporter <test_database dir> <test_tables.json> [--server "(localdb)\MSSQLLocalDB"] [--only a,b] [--parallel 4]
// Only databases whose name starts with "spider_" are ever dropped or created.

using System.Collections.Concurrent;
using System.Data;
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using Microsoft.Data.SqlClient;
using Microsoft.Data.Sqlite;

const string Prefix = "spider_";

if (args.Length < 2)
{
    Console.WriteLine("Usage: SpiderImporter <test_database dir> <test_tables.json> [--server X] [--only a,b] [--parallel N]");
    return 1;
}

var dbRoot = args[0];
var tablesJson = args[1];
var server = Opt("--server") ?? @"(localdb)\MSSQLLocalDB";
var only = Opt("--only")?.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToHashSet(StringComparer.OrdinalIgnoreCase);
var parallel = int.TryParse(Opt("--parallel"), out var p) ? p : 4;

string? Opt(string name)
{
    var i = Array.IndexOf(args, name);
    return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
}

var annotations = SpiderAnnotations.Load(tablesJson);
var dbIds = Directory.GetDirectories(dbRoot).Select(Path.GetFileName).Where(n => n != null && (only == null || only.Contains(n))).Cast<string>().OrderBy(n => n).ToList();
Console.WriteLine($"Importing {dbIds.Count} databases into {server} (parallel {parallel})");

var reports = new ConcurrentBag<DbReport>();
var sw = Stopwatch.StartNew();
var done = 0;
await Parallel.ForEachAsync(dbIds, new ParallelOptions { MaxDegreeOfParallelism = parallel }, async (dbId, ct) =>
{
    var report = new DbReport { DbId = dbId };
    try
    {
        var sqlitePath = Path.Combine(dbRoot, dbId, dbId + ".sqlite");
        var model = SqliteReader.Read(sqlitePath, annotations.GetValueOrDefault(dbId));
        TypeInference.Assign(model);
        await SqlServerWriter.WriteAsync(server, Prefix + dbId, model, report, ct);
    }
    catch (Exception ex)
    {
        report.Error = ex.Message;
    }
    reports.Add(report);
    var n = Interlocked.Increment(ref done);
    Console.WriteLine($"[{n}/{dbIds.Count}] {dbId}: {(report.Error ?? $"{report.Tables} tables, {report.Rows} rows, PK {report.PkOk}/{report.PkOk + report.PkFailed.Count}, FK {report.FkOk}/{report.FkOk + report.FkFailed.Count}")}");
});

var all = reports.OrderBy(r => r.DbId).ToList();
var reportPath = Path.Combine(AppContext.BaseDirectory, "import-report.json");
File.WriteAllText(reportPath, JsonSerializer.Serialize(all, new JsonSerializerOptions { WriteIndented = true }));
Console.WriteLine();
Console.WriteLine($"Done in {sw.Elapsed:mm\\:ss}. OK {all.Count(r => r.Error == null)}/{all.Count}, rows {all.Sum(r => r.Rows):N0}, " +
                  $"PK {all.Sum(r => r.PkOk)} ok / {all.Sum(r => r.PkFailed.Count)} failed, FK {all.Sum(r => r.FkOk)} ok / {all.Sum(r => r.FkFailed.Count)} failed");
foreach (var r in all.Where(r => r.Error != null))
    Console.WriteLine($"  FAILED {r.DbId}: {r.Error}");
Console.WriteLine($"Report: {reportPath}");
return all.Any(r => r.Error != null) ? 2 : 0;

// ----------------------------------------------------------------------------------------------------------

sealed class DbReport
{
    public string DbId { get; set; } = "";
    public int Tables { get; set; }
    public long Rows { get; set; }
    public int PkOk { get; set; }
    public List<string> PkFailed { get; set; } = [];
    public int FkOk { get; set; }
    public List<string> FkFailed { get; set; } = [];
    public List<string> TypeFallbacks { get; set; } = [];
    public string? Error { get; set; }
}

sealed class ColumnModel
{
    public required string Name { get; init; }
    public required string DeclaredType { get; init; }
    public string SqlType { get; set; } = "nvarchar(max)";
    public Kind Kind { get; set; } = Kind.Text;
    public bool NotNull { get; set; }
    public bool IsKey { get; set; } // part of a PK, FK or referenced by an FK -> must be indexable
    public bool AllWholeNumbers { get; set; } // every non-empty value is an integer (even if declared as text)
    public bool FitsInt { get; set; }
    public string? AnnotatedType { get; set; } // Spider's column_types: text / number / time / boolean / others
}

enum Kind { Int, BigInt, Float, Decimal, Bit, Date, DateTime, Text, Binary }

sealed class TableModel
{
    public required string Name { get; init; }
    public List<ColumnModel> Columns { get; } = [];
    public List<string> PrimaryKey { get; } = [];
    public List<object?[]> Rows { get; } = [];
    public ColumnModel? Col(string name) => Columns.FirstOrDefault(c => c.Name.Equals(name, StringComparison.OrdinalIgnoreCase));
}

sealed record ForeignKeyModel(string FromTable, List<string> FromColumns, string ToTable, List<string> ToColumns);

sealed class DbModel
{
    public List<TableModel> Tables { get; } = [];
    public List<ForeignKeyModel> ForeignKeys { get; } = [];
    public TableModel? Table(string name) => Tables.FirstOrDefault(t => t.Name.Equals(name, StringComparison.OrdinalIgnoreCase));
}

/// <summary>PK / FK annotations from Spider's test_tables.json (used in addition to what the SQLite file declares).</summary>
sealed record SpiderAnnotation(List<(string Table, string Column)> Columns, List<string> ColumnTypes, List<int[]> PrimaryKeys, List<int[]> ForeignKeys);

static class SpiderAnnotations
{
    public static Dictionary<string, SpiderAnnotation> Load(string path)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(path));
        var result = new Dictionary<string, SpiderAnnotation>(StringComparer.OrdinalIgnoreCase);
        foreach (var db in doc.RootElement.EnumerateArray())
        {
            var tables = db.GetProperty("table_names_original").EnumerateArray().Select(t => t.GetString()!).ToList();
            var cols = db.GetProperty("column_names_original").EnumerateArray()
                .Select(c => (Idx: c[0].GetInt32(), Name: c[1].GetString()!))
                .Select(c => (c.Idx >= 0 ? tables[c.Idx] : "", c.Name)).ToList();
            // primary_keys entries are either a column index or a list of indexes (composite key)
            var pks = db.GetProperty("primary_keys").EnumerateArray()
                .Select(e => e.ValueKind == JsonValueKind.Array ? e.EnumerateArray().Select(x => x.GetInt32()).ToArray() : [e.GetInt32()]).ToList();
            var fks = db.GetProperty("foreign_keys").EnumerateArray().Select(e => new[] { e[0].GetInt32(), e[1].GetInt32() }).ToList();
            var types = db.GetProperty("column_types").EnumerateArray().Select(t => t.GetString() ?? "").ToList();
            result[db.GetProperty("db_id").GetString()!] = new SpiderAnnotation(cols, types, pks, fks);
        }
        return result;
    }
}

static class SqliteReader
{
    public static DbModel Read(string path, SpiderAnnotation? ann)
    {
        var model = new DbModel();
        using var con = new SqliteConnection(new SqliteConnectionStringBuilder { DataSource = path, Mode = SqliteOpenMode.ReadOnly }.ToString());
        con.Open();

        var tableNames = Query(con, "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid").Select(r => (string)r[0]!).ToList();
        foreach (var tn in tableNames)
        {
            var table = new TableModel { Name = tn };
            var pkCols = new List<(long Order, string Name)>();
            foreach (var r in Query(con, $"PRAGMA table_info({Quote(tn)})"))
            {
                var name = (string)r[1]!;
                table.Columns.Add(new ColumnModel { Name = name, DeclaredType = ((string?)r[2] ?? "").Trim() });
                if ((long)r[5]! > 0) pkCols.Add(((long)r[5]!, name));
            }
            table.PrimaryKey.AddRange(pkCols.OrderBy(x => x.Order).Select(x => x.Name));

            using (var cmd = con.CreateCommand())
            {
                cmd.CommandText = $"SELECT {string.Join(",", table.Columns.Select(c => Quote(c.Name)))} FROM {Quote(tn)}";
                using var rd = cmd.ExecuteReader();
                while (rd.Read())
                {
                    var row = new object?[rd.FieldCount];
                    for (var i = 0; i < rd.FieldCount; i++)
                        row[i] = rd.IsDBNull(i) ? null : rd.GetValue(i);
                    table.Rows.Add(row);
                }
            }

            // Declared foreign keys (multi-column ones share an id)
            foreach (var g in Query(con, $"PRAGMA foreign_key_list({Quote(tn)})").GroupBy(r => (long)r[0]!))
            {
                var to = (string)g.First()[2]!;
                var from = g.OrderBy(r => (long)r[1]!).Select(r => (string)r[3]!).ToList();
                var toCols = g.OrderBy(r => (long)r[1]!).Select(r => r[4] as string).ToList();
                model.ForeignKeys.Add(new ForeignKeyModel(tn, from, to, toCols.Any(c => c == null) ? [] : toCols.Select(c => c!).ToList()));
            }
            model.Tables.Add(table);
        }

        // Resolve "REFERENCES t" without a column list = the referenced table's primary key
        for (var i = 0; i < model.ForeignKeys.Count; i++)
        {
            var fk = model.ForeignKeys[i];
            if (fk.ToColumns.Count == 0 && model.Table(fk.ToTable) is { } t && t.PrimaryKey.Count == fk.FromColumns.Count)
                model.ForeignKeys[i] = fk with { ToColumns = [.. t.PrimaryKey] };
        }

        if (ann != null)
        {
            for (var i = 0; i < ann.Columns.Count && i < ann.ColumnTypes.Count; i++)
                if (model.Table(ann.Columns[i].Table)?.Col(ann.Columns[i].Column) is { } col)
                    col.AnnotatedType = ann.ColumnTypes[i];

            // Spider's annotated keys fill the gaps of files that never declared them
            foreach (var pk in ann.PrimaryKeys)
            {
                var cols = pk.Select(i => ann.Columns[i]).ToList();
                if (model.Table(cols[0].Table) is { PrimaryKey.Count: 0 } t && cols.All(c => c.Table == cols[0].Table && t.Col(c.Column) != null))
                    t.PrimaryKey.AddRange(cols.Select(c => t.Col(c.Column)!.Name));
            }
            foreach (var fk in ann.ForeignKeys)
            {
                var (ft, fc) = ann.Columns[fk[0]];
                var (tt, tc) = ann.Columns[fk[1]];
                var exists = model.ForeignKeys.Any(x => x.FromTable.Equals(ft, StringComparison.OrdinalIgnoreCase) &&
                                                        x.FromColumns.Contains(fc, StringComparer.OrdinalIgnoreCase));
                if (!exists && model.Table(ft)?.Col(fc) != null && model.Table(tt)?.Col(tc) != null)
                    model.ForeignKeys.Add(new ForeignKeyModel(model.Table(ft)!.Name, [model.Table(ft)!.Col(fc)!.Name], model.Table(tt)!.Name, [model.Table(tt)!.Col(tc)!.Name]));
            }
        }

        // Drop FKs that point at tables/columns that don't exist (happens in a few files)
        model.ForeignKeys.RemoveAll(fk => model.Table(fk.FromTable) is not { } f || model.Table(fk.ToTable) is not { } t ||
                                          fk.ToColumns.Count != fk.FromColumns.Count ||
                                          fk.FromColumns.Any(c => f.Col(c) == null) || fk.ToColumns.Any(c => t.Col(c) == null));
        return model;
    }

    static string Quote(string name) => "\"" + name.Replace("\"", "\"\"") + "\"";

    static List<object?[]> Query(SqliteConnection con, string sql)
    {
        using var cmd = con.CreateCommand();
        cmd.CommandText = sql;
        using var rd = cmd.ExecuteReader();
        var list = new List<object?[]>();
        while (rd.Read())
        {
            var row = new object?[rd.FieldCount];
            for (var i = 0; i < rd.FieldCount; i++) row[i] = rd.IsDBNull(i) ? null : rd.GetValue(i);
            list.Add(row);
        }
        return list;
    }
}

/// <summary>Picks each column's SQL Server type from its declared SQLite type AND the values actually stored in it.</summary>
static class TypeInference
{
    static readonly string[] DateFormats =
    [
        "yyyy-MM-dd", "yyyy-MM-dd HH:mm:ss", "yyyy-MM-dd HH:mm:ss.FFFFFFF", "yyyy-MM-ddTHH:mm:ss", "yyyy-MM-ddTHH:mm:ss.FFFFFFF",
        "yyyy-MM-dd HH:mm", "yyyy/MM/dd", "yyyy/MM/dd HH:mm:ss", "yyyy-M-d", "yyyy-M-d H:mm:ss",
        "dd-MMM-yyyy", "d-MMM-yyyy", // bakery_1: 17-Oct-2007
    ];

    public static void Assign(DbModel model)
    {
        foreach (var t in model.Tables)
        {
            foreach (var c in t.PrimaryKey) t.Col(c)!.IsKey = true;
        }
        foreach (var fk in model.ForeignKeys)
        {
            foreach (var c in fk.FromColumns) model.Table(fk.FromTable)!.Col(c)!.IsKey = true;
            foreach (var c in fk.ToColumns) model.Table(fk.ToTable)!.Col(c)!.IsKey = true;
        }

        foreach (var t in model.Tables)
            for (var i = 0; i < t.Columns.Count; i++)
                Infer(t.Columns[i], t.Rows.Select(r => r[i]));

        // FK column and the column it references must have the same type in SQL Server
        foreach (var fk in model.ForeignKeys)
            for (var i = 0; i < fk.FromColumns.Count; i++)
            {
                var a = model.Table(fk.FromTable)!.Col(fk.FromColumns[i])!;
                var b = model.Table(fk.ToTable)!.Col(fk.ToColumns[i])!;
                Unify(a, b);
            }
        // a second pass settles chains (A -> B -> C)
        foreach (var fk in model.ForeignKeys)
            for (var i = 0; i < fk.FromColumns.Count; i++)
                Unify(model.Table(fk.FromTable)!.Col(fk.FromColumns[i])!, model.Table(fk.ToTable)!.Col(fk.ToColumns[i])!);
    }

    static void Unify(ColumnModel a, ColumnModel b)
    {
        if (a.SqlType == b.SqlType) return;
        var wider = Rank(a) >= Rank(b) ? a : b;
        var kind = wider.Kind;
        var type = wider.SqlType;
        if (a.Kind == Kind.Text && b.Kind == Kind.Text)
            type = TextType(Math.Max(TextLen(a), TextLen(b)), a.IsKey || b.IsKey);
        else if (a.Kind is Kind.Text || b.Kind is Kind.Text)
        {
            // An id column declared as text but holding only whole numbers ("1", "2") joins an int column: make it int too
            var text = a.Kind == Kind.Text ? a : b;
            var number = a.Kind == Kind.Text ? b : a;
            if (!text.AllWholeNumbers || number.Kind is not (Kind.Int or Kind.BigInt)) return; // real text vs number: FK is skipped
            (kind, type) = number.Kind == Kind.BigInt || !text.FitsInt ? (Kind.BigInt, "bigint") : (Kind.Int, "int");
        }
        foreach (var c in new[] { a, b }) { c.Kind = kind; c.SqlType = type; }
    }

    static int Rank(ColumnModel c) => c.Kind switch
    {
        Kind.Bit => 0, Kind.Int => 1, Kind.BigInt => 2, Kind.Decimal => 3, Kind.Float => 4, Kind.Date => 5, Kind.DateTime => 6, Kind.Text => 7, _ => 8,
    };

    static int TextLen(ColumnModel c) => c.SqlType.StartsWith("nvarchar(") && int.TryParse(c.SqlType[9..^1], out var n) ? n : 4000;

    static string TextType(int maxLen, bool isKey)
    {
        if (isKey) return $"nvarchar({Math.Min(450, Bucket(maxLen))})";
        return maxLen > 4000 ? "nvarchar(max)" : $"nvarchar({Bucket(maxLen)})";
    }

    static int Bucket(int len) => len <= 50 ? 50 : len <= 100 ? 100 : len <= 255 ? 255 : len <= 500 ? 500 : len <= 1000 ? 1000 : 4000;

    static void Infer(ColumnModel c, IEnumerable<object?> values)
    {
        var decl = c.DeclaredType.ToUpperInvariant();
        var vals = values.Where(v => v != null && !(v is string s && IsNullWord(s))).ToList();
        var hasText = vals.Any(v => v is string);
        var maxLen = vals.Count == 0 ? 0 : vals.Max(v => v is byte[] b ? b.Length : Convert.ToString(v, CultureInfo.InvariantCulture)!.Length);

        if (vals.Any(v => v is byte[]))
        {
            c.Kind = Kind.Binary; c.SqlType = "varbinary(max)"; return;
        }

        bool AllLong() => vals.All(v => v is long || (v is string s && long.TryParse(s.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out _)));
        bool AllNumber() => vals.All(v => v is long or double || (v is string s && double.TryParse(s.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out _)));
        long ToLong(object v) => v is long l ? l : long.Parse(((string)v).Trim(), CultureInfo.InvariantCulture);

        c.AllWholeNumbers = vals.Count > 0 && AllLong();
        c.FitsInt = c.AllWholeNumbers && vals.All(v => ToLong(v!) is >= int.MinValue and <= int.MaxValue);

        var isTextDecl = decl.Contains("CHAR") || decl.Contains("TEXT") || decl.Contains("CLOB");
        var isDateDecl = decl.Contains("DATE") || decl.Contains("TIME");
        var isBoolDecl = decl.StartsWith("BOOL") || decl == "BIT";
        var isRealDecl = decl.Contains("REAL") || decl.Contains("FLOA") || decl.Contains("DOUB");
        var isNumDecl = decl.Contains("NUMERIC") || decl.Contains("DECIMAL") || decl.StartsWith("NUMBER");
        var isIntDecl = decl.Contains("INT") || decl == "YEAR";

        // Empty column declared as a number but clearly holding words (imdb: writer.name INT, cast.role INT)
        if (vals.Count == 0 && !c.IsKey && System.Text.RegularExpressions.Regex.IsMatch(c.Name,
                @"(name|role|title|nationality|gender|city|country|genre|keyword|description|type)$", System.Text.RegularExpressions.RegexOptions.IgnoreCase))
        {
            c.Kind = Kind.Text; c.SqlType = TextType(50, false); return;
        }

        if (vals.Count == 0 && !c.IsKey && c.AnnotatedType is "text" or "time" or "boolean")
        {
            // Empty column: Spider's own annotation is more reliable than the declared type (imdb declares cast.role as INT)
            (c.Kind, c.SqlType) = c.AnnotatedType switch
            {
                "time" => (Kind.DateTime, "datetime2(0)"),
                "boolean" => (Kind.Bit, "bit"),
                _ => (Kind.Text, TextType(50, false)),
            };
            return;
        }

        if (vals.Count == 0)
        {
            (c.Kind, c.SqlType) = isIntDecl ? (Kind.Int, "int") : isRealDecl || isNumDecl ? (Kind.Float, "float") : isBoolDecl ? (Kind.Bit, "bit") : (Kind.Text, TextType(50, c.IsKey));
            return;
        }

        if (isBoolDecl && vals.All(v => v is long l && l is 0 or 1))
        {
            c.Kind = Kind.Bit; c.SqlType = "bit"; return;
        }

        if (isDateDecl && hasText && vals.All(v => v is string s && TryDate(s, out _)))
        {
            var hasTime = vals.Any(v => TryDate((string)v!, out var d) && d.TimeOfDay != TimeSpan.Zero);
            (c.Kind, c.SqlType) = hasTime || decl.Contains("TIME") ? (Kind.DateTime, "datetime2(0)") : (Kind.Date, "date");
            return;
        }

        // Numbers stored in a text column ("130", "8.5") become a number column, unless they look like codes
        // ("007", "+20...") where the text form matters.
        var looksLikeCodes = vals.Any(v => v is string s && s.Trim() is var t && t.Length > 1 && (t[0] == '+' || (t[0] == '0' && t[1] != '.')));
        if (isTextDecl && !looksLikeCodes && vals.Count > 0 && AllNumber())
            isTextDecl = false;

        if (!isTextDecl && !isDateDecl && AllLong() && (isIntDecl || isNumDecl || isRealDecl || isBoolDecl || decl.Length == 0 || !hasText || decl.Contains("CHAR") || decl.Contains("TEXT")))
        {
            if (isRealDecl) { c.Kind = Kind.Float; c.SqlType = "float"; return; }
            var fitsInt = vals.All(v => ToLong(v!) is >= int.MinValue and <= int.MaxValue);
            (c.Kind, c.SqlType) = fitsInt ? (Kind.Int, "int") : (Kind.BigInt, "bigint");
            return;
        }

        if (!isTextDecl && !isDateDecl && AllNumber() && (isRealDecl || isNumDecl || isIntDecl || decl.Length == 0 || !hasText || decl.Contains("CHAR") || decl.Contains("TEXT")))
        {
            c.Kind = Kind.Float; c.SqlType = "float"; return;
        }

        c.Kind = Kind.Text;
        c.SqlType = TextType(maxLen, c.IsKey && maxLen <= 450);
        if (c.IsKey && maxLen > 450) c.IsKey = false; // too long to index -> PK/FK on it will be skipped
    }

    /// <summary>Empty text or a word meaning "no value" ("null", "NA") — stored as NULL in number/date columns.</summary>
    public static bool IsNullWord(string s) => s.Trim().ToLowerInvariant() is "" or "null" or "none" or "na" or "n/a" or "nan" or "nil"
        or "0000-00-00" or "0000-00-00 00:00:00"; // MySQL-style "no date"

    public static bool TryDate(string s, out DateTime d) =>
        DateTime.TryParseExact(s.Trim(), DateFormats, CultureInfo.InvariantCulture, DateTimeStyles.None, out d) && d.Year is >= 1 and <= 9999;
}

static class SqlServerWriter
{
    public static async Task WriteAsync(string server, string dbName, DbModel model, DbReport report, CancellationToken ct)
    {
        if (!dbName.StartsWith("spider_", StringComparison.Ordinal)) throw new InvalidOperationException("refusing to touch a non-spider database");

        var master = new SqlConnectionStringBuilder { DataSource = server, InitialCatalog = "master", IntegratedSecurity = true, TrustServerCertificate = true, ConnectTimeout = 60 }.ToString();
        await using (var con = new SqlConnection(master))
        {
            await con.OpenAsync(ct);
            var q = Br(dbName);
            await Exec(con, $"IF DB_ID(N'{dbName}') IS NOT NULL BEGIN ALTER DATABASE {q} SET SINGLE_USER WITH ROLLBACK IMMEDIATE; DROP DATABASE {q}; END", ct);
            await Exec(con, $"CREATE DATABASE {q}", ct);
            await Exec(con, $"ALTER DATABASE {q} SET RECOVERY SIMPLE", ct);
        }

        var cs = new SqlConnectionStringBuilder { DataSource = server, InitialCatalog = dbName, IntegratedSecurity = true, TrustServerCertificate = true, ConnectTimeout = 60 }.ToString();
        await using var db = new SqlConnection(cs);
        await db.OpenAsync(ct);

        foreach (var t in model.Tables)
        {
            var pkCols = t.PrimaryKey.Select(n => t.Col(n)!).ToList();
            foreach (var c in pkCols)
            {
                var idx = t.Columns.IndexOf(c);
                c.NotNull = t.Rows.All(r => r[idx] != null && !(r[idx] is string s && c.Kind != Kind.Text && TypeInference.IsNullWord(s)));
            }
            var colDefs = t.Columns.Select(c => $"{Br(c.Name)} {c.SqlType} {(c.NotNull ? "NOT NULL" : "NULL")}");
            await Exec(db, $"CREATE TABLE [dbo].{Br(t.Name)} ({string.Join(", ", colDefs)})", ct);

            var dt = new DataTable();
            foreach (var c in t.Columns) dt.Columns.Add(c.Name, ClrType(c.Kind));
            foreach (var r in t.Rows)
            {
                var row = dt.NewRow();
                for (var i = 0; i < t.Columns.Count; i++)
                {
                    var v = Convert(r[i], t.Columns[i].Kind);
                    if (v == null && t.Columns[i].Kind != Kind.Text && r[i] != null && !(r[i] is string s0 && TypeInference.IsNullWord(s0)))
                        report.TypeFallbacks.Add($"{t.Name}.{t.Columns[i].Name}: '{r[i]}'");
                    row[i] = v ?? DBNull.Value;
                }
                dt.Rows.Add(row);
            }
            using (var bulk = new SqlBulkCopy(db) { DestinationTableName = $"[dbo].{Br(t.Name)}", BulkCopyTimeout = 0, BatchSize = 20000 })
            {
                foreach (DataColumn dc in dt.Columns) bulk.ColumnMappings.Add(dc.ColumnName, dc.ColumnName);
                await bulk.WriteToServerAsync(dt, ct);
            }
            report.Tables++;
            report.Rows += t.Rows.Count;

            if (pkCols.Count > 0)
            {
                try
                {
                    if (pkCols.Any(c => !c.NotNull || !c.IsKey)) throw new Exception("NULL or too-long key values");
                    await Exec(db, $"ALTER TABLE [dbo].{Br(t.Name)} ADD CONSTRAINT {Br("PK_" + t.Name)} PRIMARY KEY ({string.Join(",", pkCols.Select(c => Br(c.Name)))})", ct);
                    report.PkOk++;
                }
                catch (Exception ex)
                {
                    t.PrimaryKey.Clear();
                    report.PkFailed.Add($"{t.Name}: {First(ex.Message)}");
                }
            }
            t.Rows.Clear(); // free memory early (baseball_1 / wta_1 are ~500k rows)
        }

        var n = 0;
        foreach (var fk in model.ForeignKeys)
        {
            var from = model.Table(fk.FromTable)!;
            var to = model.Table(fk.ToTable)!;
            var label = $"{from.Name}({string.Join(",", fk.FromColumns)}) -> {to.Name}({string.Join(",", fk.ToColumns)})";
            try
            {
                for (var i = 0; i < fk.FromColumns.Count; i++)
                    if (from.Col(fk.FromColumns[i])!.SqlType != to.Col(fk.ToColumns[i])!.SqlType)
                        throw new Exception($"type mismatch {from.Col(fk.FromColumns[i])!.SqlType} vs {to.Col(fk.ToColumns[i])!.SqlType}");

                // The referenced columns must be the PK or a UNIQUE key
                var isPk = to.PrimaryKey.Count == fk.ToColumns.Count && to.PrimaryKey.All(c => fk.ToColumns.Contains(c, StringComparer.OrdinalIgnoreCase));
                if (!isPk)
                {
                    var uq = Br($"UQ_{to.Name}_{string.Join("_", fk.ToColumns)}");
                    await Exec(db, $"IF OBJECT_ID(N'dbo.{uq.Trim('[', ']').Replace("'", "''")}') IS NULL ALTER TABLE [dbo].{Br(to.Name)} ADD CONSTRAINT {uq} UNIQUE ({string.Join(",", fk.ToColumns.Select(Br))})", ct);
                }
                // WITH NOCHECK: Spider data has orphan rows; the relationship is still recorded for the schema reader
                await Exec(db, $"ALTER TABLE [dbo].{Br(from.Name)} WITH NOCHECK ADD CONSTRAINT {Br($"FK_{from.Name}_{to.Name}_{++n}")} " +
                               $"FOREIGN KEY ({string.Join(",", fk.FromColumns.Select(Br))}) REFERENCES [dbo].{Br(to.Name)} ({string.Join(",", fk.ToColumns.Select(Br))})", ct);
                report.FkOk++;
            }
            catch (Exception ex)
            {
                report.FkFailed.Add($"{label}: {First(ex.Message)}");
            }
        }

        // Keep the files small (206 databases)
        await Exec(db, "CHECKPOINT; DBCC SHRINKFILE (2, 1) WITH NO_INFOMSGS", ct);
    }

    static string First(string msg) => msg.Split('\n')[0].Trim();

    static string Br(string name) => "[" + name.Replace("]", "]]") + "]";

    static Type ClrType(Kind k) => k switch
    {
        Kind.Int => typeof(int), Kind.BigInt => typeof(long), Kind.Float => typeof(double), Kind.Decimal => typeof(decimal),
        Kind.Bit => typeof(bool), Kind.Date or Kind.DateTime => typeof(DateTime), Kind.Binary => typeof(byte[]), _ => typeof(string),
    };

    static object? Convert(object? v, Kind k)
    {
        if (v == null) return null;
        var inv = CultureInfo.InvariantCulture;
        if (k == Kind.Text) return v is double d ? d.ToString("R", inv) : System.Convert.ToString(v, inv);
        if (v is string s)
        {
            s = s.Trim();
            if (TypeInference.IsNullWord(s)) return null;
            return k switch
            {
                Kind.Int => int.TryParse(s, NumberStyles.Integer, inv, out var i) ? i : null,
                Kind.BigInt => long.TryParse(s, NumberStyles.Integer, inv, out var l) ? l : null,
                Kind.Float => double.TryParse(s, NumberStyles.Float, inv, out var f) ? f : null,
                Kind.Bit => s is "1" or "true" or "True" ? true : s is "0" or "false" or "False" ? false : null,
                Kind.Date or Kind.DateTime => TypeInference.TryDate(s, out var dt) ? dt : null,
                _ => null,
            };
        }
        return k switch
        {
            Kind.Int => v is long l && l is >= int.MinValue and <= int.MaxValue ? (int)l : null,
            Kind.BigInt => v is long l2 ? l2 : null,
            Kind.Float => v is long l3 ? (double)l3 : v is double d2 ? d2 : null,
            Kind.Bit => v is long l4 ? l4 != 0 : null,
            Kind.Binary => v as byte[],
            _ => null,
        };
    }

    static async Task Exec(SqlConnection con, string sql, CancellationToken ct)
    {
        await using var cmd = new SqlCommand(sql, con) { CommandTimeout = 0 };
        await cmd.ExecuteNonQueryAsync(ct);
    }
}
