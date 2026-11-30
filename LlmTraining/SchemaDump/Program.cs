// Runs the app's own DatabaseService / OllamaService code on the imported Spider databases
// (db "spider_<db_id>" on (localdb)\MSSQLLocalDB), so training data matches what the model sees in the app.
//
// Usage: SchemaDump <outDir> <db_id> [db_id ...]       full schema of each db -> <outDir>/<db_id>.txt
//        SchemaDump <outDir> --all
//        SchemaDump --prompts <final.jsonl> <out.jsonl>  one training prompt per question variant
using System.Diagnostics;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Ai_Voice_Agent_Floating.Services;
using Microsoft.Data.SqlClient;

const string server = @"(localdb)\MSSQLLocalDB";
static string ConnectionString(string id) => $"Server={server};Database=spider_{id};Trusted_Connection=True;TrustServerCertificate=True;";

if (args.Length > 0 && args[0] == "--prompts")
{
    await BuildPromptsAsync(args[1], args[2]);
    return;
}

var outDir = args[0];
Directory.CreateDirectory(outDir);

var ids = args.Skip(1).ToList();
if (ids is ["--all"])
{
    await using var con = new SqlConnection($"Server={server};Database=master;Trusted_Connection=True;TrustServerCertificate=True;");
    await con.OpenAsync();
    await using var cmd = new SqlCommand("SELECT name FROM sys.databases WHERE name LIKE 'spider[_]%' ORDER BY name", con);
    await using var rd = await cmd.ExecuteReaderAsync();
    ids = [];
    while (await rd.ReadAsync()) ids.Add(rd.GetString(0)["spider_".Length..]);
}

var failed = 0;
foreach (var id in ids)
{
    var sw = Stopwatch.StartNew();
    try
    {
        var svc = new DatabaseService(ConnectionString(id));
        var schema = await svc.GetDatabaseSchemaAsync();
        File.WriteAllText(Path.Combine(outDir, id + ".txt"), schema);
        Console.WriteLine($"{id}: {schema.Length} chars, {sw.ElapsedMilliseconds} ms");
        if (ids.Count <= 3) Console.WriteLine(schema + "\n");
    }
    catch (Exception ex)
    {
        failed++;
        Console.WriteLine($"{id}: FAILED {ex.Message}");
    }
}
Console.WriteLine($"done, {ids.Count - failed}/{ids.Count} ok");

// For every Egyptian variant (or the English question when a question has none): the schema the app would pick for
// that exact wording (GetRelevantSchemaAsync, maxTables 8 as in AgentWorkflow) + the app's prompt (BuildSqlPrompt).
// If the app's pick misses a table the gold SQL uses, that table's line is added, so the model never learns to
// invent tables it was not shown.
static async Task BuildPromptsAsync(string src, string dst)
{
    var tableLine = new Regex(@"^\[(?<s>[^\]]+)\]\.\[(?<t>[^\]]+)\]:", RegexOptions.Multiline);
    var sqlTable = new Regex(@"\[dbo\]\.\[(?<t>[^\]]+)\]", RegexOptions.IgnoreCase);
    var json = new JsonSerializerOptions { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    var rows = File.ReadLines(src).Where(l => l.Trim().Length > 0).Select(l => JsonNode.Parse(l)!.AsObject()).ToList();
    var byDb = rows.GroupBy(r => (string)r["db"]!).OrderBy(g => g.Key).ToList();

    Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(dst))!);
    await using var w = new StreamWriter(dst, false, new System.Text.UTF8Encoding(false));
    await File.WriteAllTextAsync(Path.ChangeExtension(dst, ".system.txt"), OllamaService.SqlSystemPrompt);

    int written = 0, patched = 0, addedTables = 0, noStrongMatch = 0, dbDone = 0;
    long chars = 0, maxChars = 0;
    var sw = Stopwatch.StartNew();
    foreach (var group in byDb)
    {
        var svc = new DatabaseService(ConnectionString(group.Key));
        var full = await svc.GetDatabaseSchemaAsync();
        var fullLines = full.Split('\n').Select(l => l.TrimEnd('\r'))
            .Where(l => tableLine.IsMatch(l))
            .ToDictionary(l => tableLine.Match(l).Groups["t"].Value, l => l, StringComparer.OrdinalIgnoreCase);

        foreach (var r in group)
        {
            var sql = (string)r["sql"]!;
            var gold = sqlTable.Matches(sql).Select(m => m.Groups["t"].Value).Distinct(StringComparer.OrdinalIgnoreCase).ToList();
            var egy = r["egy"]!.AsArray().Select(x => (string)x!).ToList();
            var questions = egy.Count > 0 ? egy : [(string)r["q"]!];

            for (int i = 0; i < questions.Count; i++)
            {
                var schema = await svc.GetRelevantSchemaAsync(questions[i], maxTables: 8);
                var lines = schema.Split('\n').Select(l => l.TrimEnd('\r')).ToList();
                var shown = lines.Where(l => tableLine.IsMatch(l)).Select(l => tableLine.Match(l).Groups["t"].Value)
                    .ToHashSet(StringComparer.OrdinalIgnoreCase);
                var missing = gold.Where(t => !shown.Contains(t) && fullLines.ContainsKey(t)).ToList();
                if (missing.Count > 0)
                {
                    var last = lines.FindLastIndex(l => tableLine.IsMatch(l));
                    lines.InsertRange(last + 1, missing.Select(t => fullLines[t]));
                    schema = string.Join(Environment.NewLine, lines);
                    patched++;
                    addedTables += missing.Count;
                }
                if (schema.StartsWith("All Tables in Database:")) noStrongMatch++;

                var prompt = OllamaService.BuildSqlPrompt(questions[i], schema);
                chars += prompt.Length;
                maxChars = Math.Max(maxChars, prompt.Length);
                var o = new JsonObject
                {
                    ["id"] = $"{r["id"]}#{i}",
                    ["qid"] = (string)r["id"]!,
                    ["db"] = group.Key,
                    ["split"] = (string)r["split"]!,
                    ["en_only"] = egy.Count == 0,
                    ["question"] = questions[i],
                    ["prompt"] = prompt,
                    ["sql"] = sql,
                    ["added_tables"] = new JsonArray(missing.Select(t => (JsonNode)t).ToArray()),
                };
                await w.WriteLineAsync(o.ToJsonString(json));
                written++;
            }
        }

        dbDone++;
        if (dbDone % 20 == 0 || dbDone == byDb.Count)
            Console.WriteLine($"{dbDone}/{byDb.Count} dbs, {written} prompts, {sw.Elapsed.TotalMinutes:F1} min");
    }

    Console.WriteLine($"prompts: {written}   avg chars: {chars / Math.Max(1, written)}   max chars: {maxChars}");
    Console.WriteLine($"prompts where the app's schema missed a gold table (added): {patched}  ({addedTables} tables)");
    Console.WriteLine($"prompts with no strong table match (all-tables directory shown): {noStrongMatch}");
    Console.WriteLine($"written: {Path.GetFullPath(dst)}");
}
