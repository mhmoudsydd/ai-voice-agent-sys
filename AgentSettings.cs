using System.IO;
using System.Text.Encodings.Web;
using System.Text.Json;

namespace Ai_Voice_Agent_Floating;

/// <summary>
/// All runtime configuration for the voice agent, so it can be attached to ANY web/desktop project's database.
/// Load order (later wins):
///   1. Built-in defaults
///   2. agentsettings.json next to the exe (shipped with the app)
///   3. %LocalAppData%\AiVoiceAgent\settings.json (saved when the user picks a database from the UI)
///   4. Environment variable AI_VOICE_AGENT_CONNECTION_STRING
///   5. Command line, e.g.  "Ai Voice Agent Floating.exe" --connection "Server=...;Database=...;" --model qwen2.5:3b
/// </summary>
public sealed class AgentSettings
{
    public string ConnectionString { get; set; } = string.Empty;
    public string OllamaUrl { get; set; } = "http://localhost:11434";
    public string OllamaModel { get; set; } = "qwen2.5:3b";
    public string SqlOllamaUrl { get; set; } = "http://localhost:11434";
    public string SqlOllamaModel { get; set; } = string.Empty;
    public string WhisperModelPath { get; set; } = "ggml-large-v3-turbo-q5_0.bin";
    public int GpuDevice { get; set; } = 1;

    // Local Offline TTS Engine:
    //   "Local"      (Default 100% Offline: uses Studio Egyptian Piper ONNX on CPU if tashkeel-v2 is in voices/, else Local VoiceTut GGUF, else Windows SAPI)
    //   "Piper"      (Force local Piper ONNX on CPU — 0% GPU, ~80ms, no internet)
    //   "VoiceTut"   (Force local VoiceTut GGUF — studio Egyptian voices, no internet)
    //   "EdgeNeural" (Optional online Microsoft Edge Neural voice)
    public string TtsEngine { get; set; } = "Local";

    // Edge Neural voices (only used if TtsEngine = "EdgeNeural"): "ar-EG-SalmaNeural", "ar-EG-ShakirNeural"
    public string NeuralVoice { get; set; } = "ar-EG-SalmaNeural";

    public string VoiceTutDirectory { get; set; } = string.Empty; // empty = auto-detect "VoiceTut" folder
    // VoiceTut Egyptian voices: Rana, Mariam, Yasmin, Sarah, Hadeer, Hanan, Yara
    public string VoiceName { get; set; } = "Rana";

    // Offline Egyptian Piper voice (.onnx + .onnx.json in voices/). Runs on CPU of ANY device with 0% GPU & no internet.
    public string VoiceModel { get; set; } = "voices/ar_EG-masri-medium.onnx";
    public int ConversationTimeoutMinutes { get; set; } = 5;
    public int MaxConversationTurns { get; set; } = 4;

    // Plain-text notes about THIS database, written once at install time (one note per line, # = comment).
    // Relative paths are next to the exe.
    public string DatabaseNotesPath { get; set; } = "database-notes.txt";

    // Only enable if verified manually; keeping it false prevents learning unverified hallucinated queries
    public bool LearnFromAnswers { get; set; } = false;

    // Keep the microphone on while the agent speaks: a question asked meanwhile is queued and answered right after
    // (with a short linking sentence). Set false if loud speakers make the agent hear itself.
    public bool ListenWhileSpeaking { get; set; } = true;

    public const string ConnectionStringEnvironmentVariable = "AI_VOICE_AGENT_CONNECTION_STRING";

    public static string BaseSettingsPath => Path.Combine(AppContext.BaseDirectory, "agentsettings.json");

    public static string UserSettingsPath => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "AiVoiceAgent",
        "settings.json");

    public static AgentSettings Load(string[] commandLineArgs)
    {
        var settings = new AgentSettings();
        settings.MergeFromFile(BaseSettingsPath);
        settings.MergeFromFile(UserSettingsPath);
        settings.Set("ConnectionString", Environment.GetEnvironmentVariable(ConnectionStringEnvironmentVariable));
        settings.ApplyCommandLine(commandLineArgs);
        return settings;
    }

    public void SaveUserSettings()
    {
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(UserSettingsPath)!);
            var json = JsonSerializer.Serialize(this, new JsonSerializerOptions
            {
                WriteIndented = true,
                Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping
            });
            File.WriteAllText(UserSettingsPath, json);
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[Settings] تعذر حفظ الإعدادات: {ex.Message}");
        }
    }

    private void MergeFromFile(string path)
    {
        if (!File.Exists(path))
            return;

        try
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(path), new JsonDocumentOptions
            {
                CommentHandling = JsonCommentHandling.Skip,
                AllowTrailingCommas = true
            });

            if (doc.RootElement.ValueKind != JsonValueKind.Object)
                return;

            foreach (var prop in doc.RootElement.EnumerateObject())
            {
                if (prop.Value.ValueKind is JsonValueKind.String or JsonValueKind.Number or JsonValueKind.True or JsonValueKind.False)
                {
                    Set(prop.Name, prop.Value.ToString());
                }
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[Settings] تعذر قراءة ملف الإعدادات '{path}': {ex.Message}");
        }
    }

    private void ApplyCommandLine(string[] args)
    {
        for (int i = 0; i < args.Length; i++)
        {
            var arg = args[i];
            if (!arg.StartsWith("--", StringComparison.Ordinal) && !arg.StartsWith('/'))
                continue;

            string key;
            string value;
            var eqIndex = arg.IndexOf('=');
            if (eqIndex > 0)
            {
                key = arg[..eqIndex];
                value = arg[(eqIndex + 1)..];
            }
            else if (i + 1 < args.Length)
            {
                key = arg;
                value = args[++i];
            }
            else
            {
                continue;
            }

            Set(key, value.Trim().Trim('"'));
        }
    }

    private void Set(string key, string? value)
    {
        if (value == null)
            return;

        var normalizedKey = key.Trim().TrimStart('-', '/').Replace("-", "").Replace("_", "").ToLowerInvariant();
        bool allowEmpty = normalizedKey is "voicemodel" or "voicetutdirectory" or "sqlollamamodel";
        if (string.IsNullOrWhiteSpace(value) && !allowEmpty)
            return;

        switch (normalizedKey)
        {
            case "connectionstring":
            case "connection":
            case "cs":
                ConnectionString = value;
                break;
            case "ollamaurl":
            case "ollama":
                OllamaUrl = value;
                break;
            case "ollamamodel":
            case "model":
                OllamaModel = value;
                break;
            case "sqlollamaurl":
            case "sqlurl":
                SqlOllamaUrl = value;
                break;
            case "sqlollamamodel":
            case "sqlmodel":
                SqlOllamaModel = value;
                break;
            case "whispermodelpath":
            case "whisper":
                WhisperModelPath = value;
                break;
            case "gpudevice":
            case "gpu":
                if (int.TryParse(value, out var gpu)) GpuDevice = gpu;
                break;
            case "ttsengine":
            case "engine":
                TtsEngine = value;
                break;
            case "neuralvoice":
                NeuralVoice = value;
                break;
            case "voicetutdirectory":
            case "voicetut":
                VoiceTutDirectory = value;
                break;
            case "voicename":
            case "voice":
                VoiceName = value;
                break;
            case "voicemodel":
                VoiceModel = value;
                break;
            case "conversationtimeoutminutes":
                if (int.TryParse(value, out var timeout) && timeout > 0) ConversationTimeoutMinutes = timeout;
                break;
            case "maxconversationturns":
                if (int.TryParse(value, out var turns) && turns > 0) MaxConversationTurns = turns;
                break;
            case "databasenotespath":
            case "notes":
                DatabaseNotesPath = value;
                break;
            case "learnfromanswers":
                if (bool.TryParse(value, out var learn)) LearnFromAnswers = learn;
                break;
            case "listenwhilespeaking":
                if (bool.TryParse(value, out var listen)) ListenWhileSpeaking = listen;
                break;
        }
    }
}
