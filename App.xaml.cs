using System.Windows;

namespace Ai_Voice_Agent_Floating
{
    /// <summary>
    /// Startup: loads settings (file / env / command line). If no database connection string is configured,
    /// asks the user for one on first run, saves it, then opens the floating voice agent.
    /// </summary>
    public partial class App : Application
    {
        protected override void OnStartup(StartupEventArgs e)
        {
            base.OnStartup(e);

            // Keep the app alive while the first-run dialog is shown (no main window exists yet)
            ShutdownMode = ShutdownMode.OnExplicitShutdown;

            var settings = AgentSettings.Load(e.Args);

            if (string.IsNullOrWhiteSpace(settings.ConnectionString))
            {
                var dialog = new ConnectionStringDialog();
                if (dialog.ShowDialog() != true)
                {
                    Shutdown();
                    return;
                }

                settings.ConnectionString = dialog.ConnectionString;
                settings.SaveUserSettings();
            }

            var mainWindow = new MainWindow(settings);
            MainWindow = mainWindow;
            ShutdownMode = ShutdownMode.OnMainWindowClose;
            mainWindow.Show();
        }
    }
}
