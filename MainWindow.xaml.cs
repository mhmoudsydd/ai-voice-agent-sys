using System.Net.Http;
using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using Ai_Voice_Agent_Floating.Services;

namespace Ai_Voice_Agent_Floating;

public partial class MainWindow : Window
{
    private readonly DatabaseService _databaseService;
    private readonly AudioService _audioService;
    private readonly OllamaService _ollamaService;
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

    public MainWindow()
    {
        InitializeComponent();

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

        // LocalDB SQL Server connection string (dynamically adapts to any database)
        const string connectionString = @"Server=(localdb)\MSSQLLocalDB;Database=VendingMachineDB;Trusted_Connection=True;TrustServerCertificate=True;";

        _databaseService = new DatabaseService(connectionString);
        _audioService = new AudioService("ggml-large-v3-turbo-q5_0.bin");
        _ollamaService = new OllamaService(new HttpClient
        {
            BaseAddress = new Uri("http://localhost:11434"),
            Timeout = TimeSpan.FromMinutes(2)
        }, "qwen2.5:3b");
        _ttsService = new TextToSpeechService();

        _agentWorkflow = new AgentWorkflow(
            _databaseService,
            _audioService,
            _ollamaService,
            _ttsService);

        // Subscribe to Live Audio & Workflow events
        _audioService.AudioLevelChanged += OnAudioLevelChanged;
        _audioService.SpeechStarted += OnSpeechStarted;
        _audioService.UtteranceCaptured += OnUtteranceCapturedAsync;
        _agentWorkflow.StatusChanged += OnWorkflowStatusChanged;

        // Preload DB schema, Whisper GPU model, AND VoiceTut-TTS "Rana" model in background on startup
        _ = Task.Run(async () =>
        {
            try
            {
                await _databaseService.GetDatabaseSchemaAsync();
                _audioService.WarmUp();
                await _ttsService.WarmUpAsync();
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[Startup Preload Error] {ex.Message}");
            }
        });

        Closed += OnWindowClosed;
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
                SetUiState(IdleBackgroundBrush, IdleBorderBrush, "اضغط لبدء المحادثة المباشرة (Live)");
                MessageBox.Show(
                    $"تعذر تشغيل الميكروفون:\n{ex.Message}",
                    "خطأ في الميكروفون",
                    MessageBoxButton.OK,
                    MessageBoxImage.Error);
            }
        }
        else if (_ttsService.IsSpeaking)
        {
            // Clicking while agent is speaking immediately interrupts its speech (manual barge-in)
            _agentWorkflow.Interrupt();
            SetUiState(
                LiveListeningBackgroundBrush,
                LiveListeningBorderBrush,
                "🟢 تمت المقاطعة — أستمع إليك الآن...");
        }
        else if (_audioService.IsUserSpeaking)
        {
            // Clicking while user is speaking immediately sends the utterance without waiting for silence
            _audioService.CommitCurrentUtteranceNow();
        }
        else
        {
            _agentWorkflow.Interrupt();
            _audioService.StopLiveListening();
            VoicePulseRing.Opacity = 0;
            PulseScaleTransform.ScaleX = 1.0;
            PulseScaleTransform.ScaleY = 1.0;
            SetUiState(IdleBackgroundBrush, IdleBorderBrush, "اضغط لبدء المحادثة المباشرة (Live)");
        }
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

    private async Task OnUtteranceCapturedAsync(string wavFilePath)
    {
        await Dispatcher.InvokeAsync(() =>
        {
            SetUiState(
                ProcessingBackgroundBrush,
                ProcessingBorderBrush,
                "⏳ جاري معالجة سؤالك...");
        });

        try
        {
            await _agentWorkflow.ProcessUserAudioAsync(wavFilePath);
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

    private void MicButton_MouseRightButtonUp(object sender, MouseButtonEventArgs e)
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
