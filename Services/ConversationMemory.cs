namespace Ai_Voice_Agent_Floating.Services;

public sealed record ConversationTurn(string Question, string Sql, string Answer, DateTime TimestampUtc);

/// <summary>
/// Short-term memory of the last few question/SQL/answer turns so follow-up questions
/// ("اسمهم إيه؟", "طب وفي مستودع مدينة نصر؟", "وكام واحد منهم شغال؟") can be resolved.
/// Automatically forgets everything after an idle timeout so old context never leaks into a new topic.
/// </summary>
public sealed class ConversationMemory
{
    private readonly List<ConversationTurn> _turns = [];
    private readonly object _lock = new();
    private readonly int _maxTurns;
    private readonly TimeSpan _idleTimeout;

    public ConversationMemory(int maxTurns = 4, TimeSpan? idleTimeout = null)
    {
        _maxTurns = Math.Max(1, maxTurns);
        _idleTimeout = idleTimeout ?? TimeSpan.FromMinutes(5);
    }

    /// <summary>Clears the memory if the last turn is older than the idle timeout. Returns true when it was cleared.</summary>
    public bool ExpireIfIdle()
    {
        lock (_lock)
        {
            if (_turns.Count > 0 && DateTime.UtcNow - _turns[^1].TimestampUtc > _idleTimeout)
            {
                _turns.Clear();
                return true;
            }

            return false;
        }
    }

    public IReadOnlyList<ConversationTurn> GetTurns()
    {
        lock (_lock)
        {
            return _turns.ToList();
        }
    }

    public void Add(string question, string sql, string answer)
    {
        lock (_lock)
        {
            _turns.Add(new ConversationTurn(question, sql, answer, DateTime.UtcNow));
            while (_turns.Count > _maxTurns)
            {
                _turns.RemoveAt(0);
            }
        }
    }

    public void Clear()
    {
        lock (_lock)
        {
            _turns.Clear();
        }
    }
}
