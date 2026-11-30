using System.Net.Http;
using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using Ai_Voice_Agent_Floating.Services;

namespace Ai_Voice_Agent_Floating;

public partial class MainWindow : Window
{
    private readonly AgentSettings _settings;
    private readonly DatabaseService _databaseService;
    private readonly AudioService _audioService;
    private readonly OllamaService _ollamaService;
    private readonly OllamaService _sqlOllamaService;
    private readonly TextToSpeechService _ttsService;
    private readonly AgentWorkflow _agentWorkflow;

    private static readonly SolidColorBrush IdleBackgroundBrush = new((Color)ColorConverter.ConvertFromString("#2563EB"));
    private static readonly SolidColorBrush IdleBorderBrush = new((Color)ColorConverter.ConvertFromString("#60A5FA"));

    private static readonly SolidColorBrush LiveListeningBackgroundBrush = new((Color)ColorConverter.ConvertFromString("#059669"));
    private static readonly SolidColorBrush LiveListeningBorderBrush = new((Color)ColorConverter.ConvertFromString("#34D399"));

    private static readonly SolidColorBrush SpeakingDetectedBackgroundBrush = new((Color)ColorConverter.ConvertFromString("#DC2626"));
    private static readonly SolidColorBrush SpeakingDetectedBorderBrush = new((Color)ColorConverter.ConvertFromString("#F87171"));

    private static readonly SolidColorBrush ProcessingBackgroundBrush = new((Color)ColorConverter.ConvertFromString("#D97706"));
    private static readonly SolidColorBrush ProcessingBorderBrush = new((Color)ColorConverter.ConvertFromString("#FBBF24"));

    private const string IdleStatusText = "اضغط لبدء المحادثة المباشرة (Live)";

    public MainWindow(AgentSettings settings)
    {
        InitializeComponent();
        _settings = settings ?? throw new ArgumentNullException(nameof(settings));

        // Ensure UTF-8 encoding in terminal so Arabic logs print clearly
        try
        {
            Console.OutputEncoding = System.Text.Encoding.UTF8;
            Console.InputEncoding = System.Text.Encoding.UTF8;
        }
        catch { }

        Console.WriteLine("================================================================================");
        Console.WriteLine("🚀 تم تشغيل المساعد الصوتي المباشر (AI Live Voice Agent - Fast & Barge-In)");
        Console.WriteLine("================================================================================");

        _databaseService = new DatabaseService(settings.ConnectionString);
        _audioService = new AudioService(settings.WhisperModelPath, settings.GpuDevice)
        {
            ListenWhileSpeaking = settings.ListenWhileSpeaking
        };
        _ollamaService = new OllamaService(new HttpClient
        {
            BaseAddress = new Uri(settings.OllamaUrl),
            // CPU-only / weak devices can need well over a minute for the first (uncached) question
            Timeout = TimeSpan.FromMinutes(5)
        }, settings.OllamaModel);
        var sqlModel = string.IsNullOrWhiteSpace(settings.SqlOllamaModel)
            ? settings.OllamaModel
            : settings.SqlOllamaModel;
        _sqlOllamaService = new OllamaService(new HttpClient
        {
            BaseAddress = new Uri(string.IsNullOrWhiteSpace(settings.SqlOllamaUrl)
                ? settings.OllamaUrl
                : settings.SqlOllamaUrl),
            Timeout = TimeSpan.FromMinutes(5)
        }, sqlModel);
        _ttsService = new TextToSpeechService(
            settings.VoiceTutDirectory,
            settings.VoiceName,
            settings.GpuDevice,
            settings.VoiceModel,
            settings.TtsEngine,
            settings.NeuralVoice);

        _agentWorkflow = new AgentWorkflow(
            _databaseService,
            _audioService,
            _ollamaService,
            _ttsService,
            new ConversationMemory(settings.MaxConversationTurns, TimeSpan.FromMinutes(settings.ConversationTimeoutMinutes)),
            _sqlOllamaService);

        // Subscribe to Live Audio & Workflow events
        _audioService.AudioLevelChanged += OnAudioLevelChanged;
        _audioService.SpeechStarted += OnSpeechStarted;
        _audioService.UtteranceCaptured += OnUtteranceCapturedAsync;
        _agentWorkflow.StatusChanged += OnWorkflowStatusChanged;

        // On first run: read & index the whole database (tables, keys, entity names),
        // teach Whisper the DB vocabulary, then warm up Whisper GPU + VoiceTut TTS in background.
        _ = Task.Run(async () =>
        {
            await LoadDatabaseAsync();

            // Load the LLM and let it read the fixed SQL rules once now, instead of during the first question
            _ = Task.Run(async () =>
            {
                try { await _ollamaService.WarmUpAsync(); }
                catch (Exception ex) { Console.WriteLine($"[Startup Ollama Warm-up Error] {ex.Message}"); }
            });
            _ = Task.Run(async () =>
            {
                try
                {
                    if (!ReferenceEquals(_sqlOllamaService, _ollamaService))
                        await _sqlOllamaService.WarmUpAsync();
                }
                catch (Exception ex) { Console.WriteLine($"[Startup SQL Ollama Warm-up Error] {ex.Message}"); }
            });

            try { _audioService.WarmUp(); }
            catch (Exception ex) { Console.WriteLine($"[Startup Whisper Error] {ex.Message}"); }

            try { await _ttsService.WarmUpAsync(); }
            catch (Exception ex) { Console.WriteLine($"[Startup TTS Error] {ex.Message}"); }
        });

        Closed += OnWindowClosed;
    }

    private async Task LoadDatabaseAsync()
    {
        await Dispatcher.InvokeAsync(() => StatusTextBlock.Text = "⏳ جاري قراءة قاعدة البيانات...");

        try
        {
            await _databaseService.GetDatabaseSchemaAsync();
            _audioService.SetVocabularyHint(_databaseService.GetVocabularyTerms(maxTerms: 20));

            // Auto-generate per-database dictionary & notes file (if new) + load notes & learned questions for THIS database
            var perDbNotesPath = _databaseService.EnsureDatabaseNotesDictionaryFile(_settings.DatabaseNotesPath);
            var knowledge = new KnowledgeStore(_databaseService.DatabaseKey, perDbNotesPath, _settings.DatabaseNotesPath);
            _agentWorkflow.Knowledge = knowledge;
            _agentWorkflow.LearnFromAnswers = _settings.LearnFromAnswers;
            Console.WriteLine($"[Knowledge] {knowledge.NoteCount} ملاحظة و {knowledge.ExampleCount} سؤال متعلم للداتا بيز دي.");

            await Dispatcher.InvokeAsync(() =>
            {
                if (!_audioService.IsLiveMode)
                {
                    StatusTextBlock.Text = $"✅ قريت قاعدة {_databaseService.DatabaseName} ({_databaseService.TableCount} جدول) — اضغط واسأل";
                }
            });
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[Startup DB Error] {ex.Message}");
            await Dispatcher.InvokeAsync(() =>
            {
                StatusTextBlock.Text = "⚠️ تعذر الاتصال بقاعدة البيانات — كليك يمين ← تغيير قاعدة البيانات";
            });
        }
    }

    private void MicButton_Click(object sender, RoutedEventArgs e)
    {
        if (!_audioService.IsLiveMode)
        {
            try
            {
                _audioService.StartLiveListening();
                SetUiState(
                    LiveListeningBackgroundBrush,
                    LiveListeningBorderBrush,
                    "🟢 وضع Live نشط — تحدث مباشرة...");
                VoicePulseRing.Opacity = 0.7;
            }
            catch (Exception ex)
            {
                SetUiState(IdleBackgroundBrush, IdleBorderBrush, IdleStatusText);
                MessageBox.Show(
                    $"تعذر تشغيل الميكروفون:\n{ex.Message}",
                    "خطأ في الميكروفون",
                    MessageBoxButton.OK,
                    MessageBoxImage.Error);
            }
        }
        else if (_ttsService.IsSpeaking)
        {
            if (_audioService.IsUserSpeaking)
            {
                // Clicking while user is speaking sends the utterance immediately to be answered right after
                _audioService.CommitCurrentUtteranceNow();
            }
            // Do not abruptly interrupt: the agent finishes answering normally and then answers your question
        }
        else if (_audioService.IsUserSpeaking)
        {
            // Clicking while user is speaking immediately sends the utterance without waiting for silence
            _audioService.CommitCurrentUtteranceNow();
        }
        else
        {
            StopLiveMode();
        }
    }

    private void StopLiveMode()
    {
        _agentWorkflow.Interrupt();
        _audioService.StopLiveListening();
        VoicePulseRing.Opacity = 0;
        PulseScaleTransform.ScaleX = 1.0;
        PulseScaleTransform.ScaleY = 1.0;
        SetUiState(IdleBackgroundBrush, IdleBorderBrush, IdleStatusText);
    }

    private void OnAudioLevelChanged(double rms)
    {
        Dispatcher.BeginInvoke(() =>
        {
            if (!_audioService.IsLiveMode)
            {
                VoicePulseRing.Opacity = 0;
                return;
            }

            double normalized = Math.Min(1.0, rms * 18.0);
            double scale = 1.0 + (normalized * 0.35);
            PulseScaleTransform.ScaleX = scale;
            PulseScaleTransform.ScaleY = scale;
            VoicePulseRing.Opacity = 0.35 + (normalized * 0.65);
        });
    }

    private void OnSpeechStarted()
    {
        Dispatcher.BeginInvoke(() =>
        {
            if (_audioService.IsLiveMode)
            {
                SetUiState(
                    SpeakingDetectedBackgroundBrush,
                    SpeakingDetectedBorderBrush,
                    "🎙️ أسمعك... أكمل سؤالك (أو اضغط للإرسال الفوري)");
            }
        });
    }

    private async Task OnUtteranceCapturedAsync(string wavFilePath, bool heardWhileAgentSpoke)
    {
        if (!_ttsService.IsSpeaking)
        {
            await Dispatcher.InvokeAsync(() =>
            {
                SetUiState(
                    ProcessingBackgroundBrush,
                    ProcessingBorderBrush,
                    "⏳ جاري معالجة سؤالك...");
            });
        }

        try
        {
            await _agentWorkflow.ProcessUserAudioAsync(wavFilePath, heardWhileAgentSpoke);
        }
        catch (Exception ex)
        {
            await Dispatcher.InvokeAsync(() =>
            {
                StatusTextBlock.Text = $"⚠️ {ex.Message.Split('\n')[0]}";
            });
            await Task.Delay(2000);
        }
        finally
        {
            await Dispatcher.InvokeAsync(() =>
            {
                if (_audioService.IsLiveMode && !_audioService.IsUserSpeaking)
                {
                    SetUiState(
                        LiveListeningBackgroundBrush,
                        LiveListeningBorderBrush,
                        "🟢 أستمع إليك — اسأل سؤالك التالي...");
                }
            });
        }
    }

    private void OnWorkflowStatusChanged(string statusText)
    {
        Dispatcher.BeginInvoke(() =>
        {
            StatusTextBlock.Text = statusText;
        });
    }

    private void SetUiState(Brush background, Brush border, string statusText)
    {
        MicButton.Background = background;
        MicButton.BorderBrush = border;
        StatusTextBlock.Text = statusText;
    }

    private void Window_MouseLeftButtonDown(object sender, MouseButtonEventArgs e)
    {
        if (e.ButtonState == MouseButtonState.Pressed)
        {
            DragMove();
        }
    }

    private void ChangeDatabase_Click(object sender, RoutedEventArgs e)
    {
        var dialog = new ConnectionStringDialog(_settings.ConnectionString) { Owner = this };
        if (dialog.ShowDialog() != true)
            return;

        if (_audioService.IsLiveMode)
        {
            StopLiveMode();
        }

        _settings.ConnectionString = dialog.ConnectionString;
        _settings.SaveUserSettings();

        _databaseService.ChangeConnectionString(dialog.ConnectionString);
        _agentWorkflow.StartNewConversation();
        _ = Task.Run(LoadDatabaseAsync);
    }

    private void ReloadDatabase_Click(object sender, RoutedEventArgs e)
    {
        _databaseService.ClearCache();
        _agentWorkflow.StartNewConversation();
        _ = Task.Run(LoadDatabaseAsync);
    }

    private void OpenDatabaseNotes_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var notesPath = _databaseService.EnsureDatabaseNotesDictionaryFile(_settings.DatabaseNotesPath);
            var proc = System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo
            {
                FileName = "notepad.exe",
                Arguments = $"\"{notesPath}\"",
                UseShellExecute = true
            });

            StatusTextBlock.Text = $"📝 فتحتلك قاموس {_databaseService.DatabaseName} — اكتب أي ملاحظة واحفظ الملف";

            if (proc != null)
            {
                _ = Task.Run(async () =>
                {
                    try
                    {
                        await proc.WaitForExitAsync();
                        _databaseService.ReloadCodeMappingsFromFile(_settings.DatabaseNotesPath);
                        _agentWorkflow.Knowledge?.Reload();
                        await Dispatcher.InvokeAsync(() =>
                        {
                            StatusTextBlock.Text = $"✅ تم تحديث أكواد وملاحظات {_databaseService.DatabaseName}";
                        });
                    }
                    catch { }
                });
            }
        }
        catch (Exception ex)
        {
            MessageBox.Show($"تعذر فتح ملف الملاحظات:\n{ex.Message}", "خطأ", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void NewConversation_Click(object sender, RoutedEventArgs e)
    {
        _agentWorkflow.StartNewConversation();
        StatusTextBlock.Text = "🧹 بدأنا محادثة جديدة — اسأل اللي انت عايزه";
    }

    private void WrongAnswer_Click(object sender, RoutedEventArgs e)
    {
        bool removed = _agentWorkflow.ForgetLastLearnedAnswer();
        StatusTextBlock.Text = removed
            ? "👍 تمام، مسحت الإجابة دي من اللي اتعلمته — اسأل تاني بطريقة تانية"
            : "مفيش إجابة متعلمة أمسحها للسؤال الأخير";
    }

    private void Exit_Click(object sender, RoutedEventArgs e)
    {
        Close();
    }

    private void OnWindowClosed(object? sender, EventArgs e)
    {
        _agentWorkflow.Interrupt();
        _audioService.Dispose();
        _ttsService.Dispose();
    }
}
