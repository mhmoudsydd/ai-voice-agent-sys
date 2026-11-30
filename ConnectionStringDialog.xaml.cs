using System.Windows;
using System.Windows.Media;
using Microsoft.Data.SqlClient;

namespace Ai_Voice_Agent_Floating;

public partial class ConnectionStringDialog : Window
{
    public string ConnectionString { get; private set; } = string.Empty;

    public ConnectionStringDialog(string? currentConnectionString = null)
    {
        InitializeComponent();
        ConnectionStringTextBox.Text = currentConnectionString ?? string.Empty;
        Loaded += (_, _) => ConnectionStringTextBox.Focus();
    }

    private async void ConnectButton_Click(object sender, RoutedEventArgs e)
    {
        var connectionString = ConnectionStringTextBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(connectionString))
        {
            ShowResult("⚠️ اكتب الـ Connection String الأول.", Brushes.DarkOrange);
            return;
        }

        ConnectButton.IsEnabled = false;
        ShowResult("⏳ جاري الاتصال بقاعدة البيانات...", Brushes.Gray);

        try
        {
            var builder = new SqlConnectionStringBuilder(connectionString);
            if (builder.ConnectTimeout > 15)
                builder.ConnectTimeout = 15;

            await using var connection = new SqlConnection(builder.ConnectionString);
            await connection.OpenAsync();

            await using var command = connection.CreateCommand();
            command.CommandText = "SELECT COUNT(*) FROM INFORMATION_SCHEMA.TABLES WHERE TABLE_TYPE = 'BASE TABLE'";
            var tableCount = Convert.ToInt32(await command.ExecuteScalarAsync());

            if (tableCount == 0)
            {
                ShowResult("⚠️ الاتصال نجح، بس قاعدة البيانات دي مفيهاش أي جداول.", Brushes.DarkOrange);
                return;
            }

            ShowResult($"✅ تم الاتصال بنجاح — لقيت {tableCount} جدول.", Brushes.Green);
            ConnectionString = connectionString;
            DialogResult = true;
        }
        catch (Exception ex)
        {
            ShowResult($"❌ تعذر الاتصال: {ex.Message}", Brushes.Firebrick);
        }
        finally
        {
            ConnectButton.IsEnabled = true;
        }
    }

    private void ShowResult(string text, Brush color)
    {
        ResultTextBlock.Text = text;
        ResultTextBlock.Foreground = color;
    }
}
