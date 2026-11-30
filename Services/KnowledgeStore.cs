using System.IO;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Ai_Voice_Agent_Floating.Services;

/// <summary>
/// What the agent knows about ONE specific database beyond its keys:
///  1. Notes written once by whoever installs the agent (database-notes.txt), e.g.
///     "منتجات الماكينة = المنتجات اللي في الأدراج (TrayProductAssignments)".
///  2. Questions the LLM already answered successfully on this database, with their SQL.
///     An identical question is answered instantly from here; similar ones are shown to the LLM as examples,
///     so the agent gets smarter on each database with use — without a bigger model.
/// </summary>
public sealed class KnowledgeStore
{
    private const int MaxExamples = 300;

    private sealed record LearnedExample(string Question, string NormalizedQuestion, string Sql, DateTime SavedUtc, int Uses);

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping
    };

    // Words that say nothing about WHAT is asked (ignored when comparing questions / picking notes)
    private static readonly HashSet<string> StopWords = new(StringComparer.Ordinal)
    {
        "عندنا", "عندي", "عندك", "كام", "كم", "ايه", "اي", "هو", "هي", "هم", "في", "من", "على", "علي", "عن", "مع",
        "ممكن", "تقولي", "قولي", "عايز", "اعرف", "يا", "طب", "طيب", "بقى", "بقي", "دلوقتي", "لو", "اللي", "الي", "ده", "دي",
        "دول", "بتاع", "بتاعت", "كل", "و", "او", "ولا", "مين", "فين", "امتى", "ازاي", "ليه", "هل", "the"
    };

    private readonly object _lock = new();
    private readonly string _examplesPath;
    private readonly string? _notesPath;
    private readonly string? _sharedNotesPath;
    private List<LearnedExample> _examples = [];
    private List<string> _notes = [];
    private string? _lastSavedNormalizedQuestion;

    public string? ActiveNotesFilePath => _notesPath ?? _sharedNotesPath;

    /// <param name="databaseKey">Identifies the database (e.g. "server_database"), so each database learns separately.</param>
    /// <param name="notesFilePath">Optional per-database notes file (e.g. database-notes-MyDB.txt).</param>
    /// <param name="sharedNotesFilePath">Optional shared notes file (database-notes.txt).</param>
    public KnowledgeStore(string databaseKey, string? notesFilePath, string? sharedNotesFilePath = null)
    {
        var safeKey = Regex.Replace(databaseKey, @"[^\w\-.]+", "_").Trim('_');
        if (safeKey.Length == 0)
            safeKey = "default";

        var folder = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "AiVoiceAgent",
            "knowledge");
        _examplesPath = Path.Combine(folder, safeKey + ".examples.json");

        if (!string.IsNullOrWhiteSpace(notesFilePath))
        {
            _notesPath = Path.IsPathRooted(notesFilePath)
                ? notesFilePath
                : Path.Combine(AppContext.BaseDirectory, notesFilePath);
        }

        if (!string.IsNullOrWhiteSpace(sharedNotesFilePath))
        {
            _sharedNotesPath = Path.IsPathRooted(sharedNotesFilePath)
                ? sharedNotesFilePath
                : Path.Combine(AppContext.BaseDirectory, sharedNotesFilePath);
            if (!File.Exists(_sharedNotesPath))
            {
                var devShared = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", sharedNotesFilePath));
                if (File.Exists(devShared))
                    _sharedNotesPath = devShared;
            }
        }

        Reload();
    }

    public int ExampleCount { get { lock (_lock) return _examples.Count; } }
    public int NoteCount { get { lock (_lock) return _notes.Count; } }

    public void Reload()
    {
        lock (_lock)
        {
            _notes = LoadNotes(_notesPath)
                .Concat(LoadNotes(_sharedNotesPath))
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .ToList();
            _examples = LoadExamples(_examplesPath);
        }
    }

    /// <summary>SQL of a previously answered question with the same wording (after normalization), or null.</summary>
    public string? FindExactSql(string question)
    {
        var normalized = NormalizeQuestion(question);
        if (normalized.Length == 0)
            return null;

        lock (_lock)
        {
            var index = _examples.FindIndex(e => e.NormalizedQuestion == normalized);
            if (index < 0)
                return null;

            var example = _examples[index];
            _examples[index] = example with { Uses = example.Uses + 1 };
            return example.Sql;
        }
    }

    /// <summary>
    /// Builds the prompt block with the notes and solved examples relevant to this question
    /// (empty string when there is nothing relevant, so the prompt stays short).
    /// </summary>
    public string BuildPromptBlock(string question, int maxNotes = 4, int maxExamples = 2)
    {
        var questionTokens = Tokenize(question);
        if (questionTokens.Count == 0)
            return string.Empty;

        List<string> notes;
        List<LearnedExample> examples;
        lock (_lock)
        {
            notes = _notes
                .Select(n => (Note: n, Score: Overlap(questionTokens, Tokenize(n))))
                .Where(x => x.Score > 0)
                .OrderByDescending(x => x.Score)
                .Take(maxNotes)
                .Select(x => x.Note)
                .ToList();

            examples = _examples
                .Select(e => (Example: e, Score: Similarity(questionTokens, Tokenize(e.Question))))
                .Where(x => x.Score >= 0.34)
                .OrderByDescending(x => x.Score)
                .Take(maxExamples)
                .Select(x => x.Example)
                .ToList();
        }

        if (notes.Count == 0 && examples.Count == 0)
            return string.Empty;

        var sb = new StringBuilder();
        if (notes.Count > 0)
        {
            sb.AppendLine("DATABASE NOTES (from the owner of THIS database — follow them):");
            foreach (var note in notes)
                sb.AppendLine("- " + note);
        }

        if (examples.Count > 0)
        {
            sb.AppendLine("SOLVED QUESTIONS ON THIS DATABASE (correct SQL — reuse their tables and JOINs):");
            foreach (var example in examples)
                sb.AppendLine($"Q: {example.Question} -> {example.Sql}");
        }

        return sb.ToString().TrimEnd();
    }

    /// <summary>Saves a question the LLM answered successfully (only stand-alone questions, not follow-ups).</summary>
    public void Remember(string question, string sql)
    {
        var normalized = NormalizeQuestion(question);
        if (normalized.Length == 0 || string.IsNullOrWhiteSpace(sql))
            return;

        lock (_lock)
        {
            _examples.RemoveAll(e => e.NormalizedQuestion == normalized);
            _examples.Add(new LearnedExample(question.Trim(), normalized, sql.Trim(), DateTime.UtcNow, 0));

            // Keep the most useful / most recent ones
            if (_examples.Count > MaxExamples)
            {
                _examples = _examples
                    .OrderByDescending(e => e.Uses)
                    .ThenByDescending(e => e.SavedUtc)
                    .Take(MaxExamples)
                    .ToList();
            }

            _lastSavedNormalizedQuestion = normalized;
            SaveExamples();
        }
    }

    /// <summary>Removes the learned SQL of this question (or the last saved one) after the user says the answer was wrong.</summary>
    public bool Forget(string? question)
    {
        lock (_lock)
        {
            var normalized = question != null ? NormalizeQuestion(question) : _lastSavedNormalizedQuestion;
            if (string.IsNullOrEmpty(normalized))
                return false;

            bool removed = _examples.RemoveAll(e => e.NormalizedQuestion == normalized) > 0;
            if (removed)
                SaveExamples();
            return removed;
        }
    }

    private void SaveExamples()
    {
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(_examplesPath)!);
            File.WriteAllText(_examplesPath, JsonSerializer.Serialize(_examples, JsonOptions));
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[Knowledge] تعذر حفظ الأسئلة المتعلمة: {ex.Message}");
        }
    }

    private static List<LearnedExample> LoadExamples(string path)
    {
        try
        {
            if (File.Exists(path))
                return JsonSerializer.Deserialize<List<LearnedExample>>(File.ReadAllText(path)) ?? [];
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[Knowledge] تعذر قراءة الأسئلة المتعلمة: {ex.Message}");
        }

        return [];
    }

    private static List<string> LoadNotes(string? path)
    {
        if (path == null || !File.Exists(path))
            return [];

        try
        {
            return File.ReadAllLines(path)
                .Select(l => l.Trim())
                .Where(l => l.Length > 0 && !l.StartsWith('#'))
                .ToList();
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[Knowledge] تعذر قراءة ملف الملاحظات '{path}': {ex.Message}");
            return [];
        }
    }

    private static string NormalizeQuestion(string question) => string.Join(' ', TokenizeAll(question));

    private static List<string> TokenizeAll(string text)
    {
        var sb = new StringBuilder(text.Length);
        foreach (var c in text)
        {
            sb.Append(c switch
            {
                'أ' or 'إ' or 'آ' or 'ٱ' => 'ا',
                'ة' => 'ه',
                'ى' => 'ي',
                'ؤ' => 'و',
                'ئ' => 'ي',
                _ when c is >= 'ً' and <= 'ٟ' or 'ـ' => '\0',
                _ when char.IsLetterOrDigit(c) => char.ToLowerInvariant(c),
                _ => ' '
            });
        }

        return sb.ToString().Replace("\0", "")
            .Split(' ', StringSplitOptions.RemoveEmptyEntries)
            .ToList();
    }

    /// <summary>Meaningful word stems: stop words removed, "و/ف" + "ال" prefixes stripped.</summary>
    private static HashSet<string> Tokenize(string text)
    {
        var tokens = new HashSet<string>(StringComparer.Ordinal);
        foreach (var raw in TokenizeAll(text))
        {
            var word = raw;
            if (StopWords.Contains(word))
                continue;
            if (word.Length > 3 && (word[0] == 'و' || word[0] == 'ف') && !StopWords.Contains(word[1..]))
                word = word[1..];
            if (word.Length > 4 && (word.StartsWith("ال") || word.StartsWith("لل")))
                word = word[2..];
            if (StopWords.Contains(word) || (word.Length < 2 && !char.IsDigit(word[0])))
                continue;
            tokens.Add(word);
        }

        return tokens;
    }

    private static bool SameStem(string a, string b) =>
        a == b || (a.Length >= 3 && b.Length >= 3 && (a.StartsWith(b) || b.StartsWith(a)));

    private static int Overlap(HashSet<string> question, HashSet<string> other) =>
        question.Count(q => other.Any(o => SameStem(q, o)));

    private static double Similarity(HashSet<string> a, HashSet<string> b)
    {
        if (a.Count == 0 || b.Count == 0)
            return 0;
        int shared = Overlap(a, b);
        return shared / (double)(a.Count + b.Count - shared);
    }
}
