using System.Text.RegularExpressions;

namespace Ai_Voice_Agent_Floating.Services;

/// <summary>
/// Everyday talk that is NOT about the database ("السلام عليكم", "عامل إيه؟", "شكرا", "إنت مين؟")
/// answered instantly in Egyptian Arabic — like a person, not a report. Several phrasings, rotated.
/// </summary>
public static class SmallTalk
{
    private sealed record Topic(Regex Pattern, string[] Replies, string? ShortReply);

    private static Regex P(string pattern) => new(pattern, RegexOptions.Compiled | RegexOptions.IgnoreCase);

    private static readonly Topic[] Topics =
    [
        new(P(@"(?:ال)?سلام\s+(?:عليكم|عليك)(?:\s+ورحم[هة]\s+الله(?:\s+وبركاته)?)?"),
            ["وعليكم السلام ورحمة الله، أهلا بيك. قولي عايز تعرف إيه.",
             "وعليكم السلام، نورت. أقدر أساعدك في إيه؟"],
            "وعليكم السلام، "),

        new(P(@"صباح\s+(?:الخير|الفل|النور|الورد)"),
            ["صباح النور، يوم جميل إن شاء الله. تحب أعرفلك إيه؟",
             "صباح الفل، قولي أقدر أساعدك في إيه النهارده."],
            "صباح النور، "),

        new(P(@"مساء\s+(?:الخير|الفل|النور|الورد)"),
            ["مساء النور، أقدر أساعدك في إيه؟",
             "مساء الفل، قولي عايز تعرف إيه."],
            "مساء النور، "),

        new(P(@"(?:عامل|عامله|عاملة|عاملين)\s+(?:إيه|ايه)|(?:إزيك|ازيك|إزيكم|ازيكم|ازاي\s+الحال|إزاي\s+الحال)|(?:أخبارك|اخبارك|إيه\s+الأخبار|ايه\s+الاخبار|إيه\s+الاخبار|ايه\s+الأخبار)"),
            ["الحمد لله تمام، وانت عامل إيه؟ قولي أقدر أساعدك في إيه.",
             "الحمد لله كويس، تسلم على السؤال. قولي تحب أعرفلك إيه.",
             "كله تمام الحمد لله. عايز تعرف حاجة من البيانات؟"],
            null), // "الجو عامل إيه؟" is not asking how I am, so no greeting in front of other questions

        new(P(@"^(?:أهلا|اهلا|أهلين|اهلين|هاي|هلو|هالو|مرحبا|يا\s+هلا)\b"),
            ["أهلا بيك، نورت. قولي عايز تعرف إيه.",
             "أهلا وسهلا، أقدر أساعدك في إيه؟"],
            "أهلا بيك، "),

        new(P(@"(?:شكرا|شكراً|متشكر|متشكرين|مرسي|ميرسي|تسلم|تسلمي|ربنا\s+يخليك|الله\s+يخليك|جزاك\s+الله)"),
            ["العفو، ده واجبي. لو عايز أي حاجة تانية أنا موجود.",
             "على إيه بس، تحت أمرك في أي وقت.",
             "العفو، تحت أمرك في أي سؤال."],
            null),

        new(P(@"(?:(?:إنت|انت|انتي|إنتي)\s+مين|مين\s+(?:إنت|انت|انتي|إنتي)|اسمك\s+(?:إيه|ايه)|عرفني\s+بنفسك)"),
            ["أنا المساعد الصوتي بتاعك، بجاوبك بالمصري على أي سؤال عن بيانات شغلك.",
             "أنا مساعدك الصوتي، بقرا الداتا بيز بتاعتك وأرد عليك على طول. اسألني عن أي حاجة فيها."],
            null),

        new(P(@"(?:(?:بتعمل|تقدر\s+تعمل|بتعرف\s+تعمل|ممكن\s+تعمل)\s+(?:إيه|ايه)|تقدر\s+تساعدني\s+(?:في|ف)\s+(?:إيه|ايه)|بتقدر\s+تعمل\s+(?:إيه|ايه))"),
            ["أقدر أقولك أي حاجة من الداتا بيز، زي الأعداد، والأسامي، والأسعار، والإجماليات. وتقدر تسألني سؤال ورا سؤال."],
            null),

        new(P(@"(?:مع\s+السلام[هة]|^سلام$|باي|تصبح\s+على\s+خير|تصبحوا\s+على\s+خير|أشوفك\s+بعدين|اشوفك\s+بعدين)"),
            ["مع السلامة، في رعاية الله.",
             "وانت من أهله، أشوفك على خير.",
             "مع السلامة، لو احتجت حاجة أنا هنا."],
            null),

        new(P(@"^(?:تمام|ماشي|كويس|حلو|جميل|برافو|عاش|حلو\s+أوي|حلو\s+اوي|جامد|ممتاز|أوكي|اوكي|اوك)$"),
            ["تمام، لو عايز تسأل عن حاجة تانية أنا موجود.",
             "ماشي، تحت أمرك."],
            null),
    ];

    // Words that don't change what was said ("يا باشا", "بقى", "النهارده" ...)
    private static readonly Regex Filler = P(
        @"\b(?:يا|بقى|بقي|إنت|انت|انتي|إنتي|النهارده|كده|معلش|باشا|حبيبي|صاحبي|يسطا|أسطى|اسطى|برضه|بردو|و|طيب|طب|بيك|بيكي|بيكم|ليك|ليكي|عليك|جماعة|جماعه|خالص|أوي|اوي|جدا|جداً|كتير|قوي|ورحمة|الله|وبركاته)\b");

    private static int _rotation;

    /// <summary>
    /// The whole utterance is small talk -> an instant reply. If it greets AND asks about data
    /// ("صباح الخير، عندنا كام منتج؟"), <paramref name="greetingPrefix"/> gets "صباح النور! " to put before the data answer.
    /// </summary>
    // ===== Common non-data topics (only used when the utterance is NOT a data question) =====
    // The small local model is weak at free Egyptian chit-chat, so the usual topics get hand-written replies.
    private static readonly Topic[] MoodTopics =
    [
        new(P(@"(?:تعبان|تعبانه|تعبانة|مرهق|مضايق|مضايقه|زعلان|زعلانه|مخنوق|مخنوقه|مكتئب|متضايق)"),
            ["ألف سلامة عليك، خد لك بريك صغير واشرب حاجة سخنة، وأنا هنا لو احتجت أي حاجة.",
             "معلش، ربنا يهونها عليك. لو في حاجة في الشغل أقدر أخففها عليك قولي."],
            null),
        new(P(@"(?:زهقان|زهقانه|زهقت|ملل|مزهق)"),
            ["طب ما تسألني سؤال عن الشغل نكسر بيه الملل، ولا أقولك نكتة؟"],
            null),
        new(P(@"(?:مبسوط|مبسوطه|مبسوطة|فرحان|فرحانه|فرحانة|سعيد)"),
            ["يا رب دايما مبسوط، ربنا يفرحك كمان وكمان.",
             "ده خبر حلو، ربنا يديمها عليك."],
            null),
        new(P(@"(?:ذكي|شاطر|شاطره|جامد|عسل|برافو\s+عليك|حبيبي|بحبك|انت\s+حلو|إنت\s+حلو|صوتك\s+حلو)"),
            ["ربنا يخليك، ده من ذوقك. وأنا تحت أمرك في أي سؤال.",
             "تسلم، كلك ذوق والله."],
            null),
        new(P(@"(?:ألو|الو|سامعني|بتسمعني|انت\s+معايا|إنت\s+معايا|صوتي\s+واضح|تيست|تجرب[هة])"),
            ["أيوه سامعك كويس وواضح، اتفضل اسألني عن اللي تحبه.",
             "سامعك تمام، قولي عايز تعرف إيه من البيانات."],
            null),
        new(P(@"(?:مش\s+فاهم|مفهمتش|يعني\s+(?:إيه|ايه)|عيد\s+تاني|قول\s+تاني|بتقول\s+(?:إيه|ايه)|مسمعتش)"),
            ["حقك عليا، قولي بس عايز تعرف إيه من السيستم وأنا أجاوبك بوضوح.",
             "معلش، اسألني تاني بهدوء وأنا أجيبلك المعلومة من الداتا بيز على طول."],
            null),
        new(P(@"(?:مش\s+عارف\s+أسأل|مش\s+عارف\s+اسأل|أسألك\s+(?:إيه|ايه)|اسألك\s+(?:إيه|ايه)|ساعدني)"),
            ["تقدر تسألني عن أي حاجة في السيستم، زي الأعداد، أو الأسامي، أو الأسعار، أو الإجماليات."],
            null),
        new(P(@"(?:نكت[هة]|نكت|ضحكني|اضحك|حاجة\s+تضحك)"),
            ["مرة واحد بخيل اتصل بالدليفري وقاله ابعتلي المنيو بس، الأكل مش لازم.",
             "مرة نملة اتجوزت فيل، تاني يوم الفيل مات، قعدت النملة تقول يا نهار أبيض، هقضي عمري كله أحفر قبره.",
             "مرة واحد نام في المكتبة، صحي لقى نفسه مثقف.",
             "واحد بيسأل صاحبه، إنت ليه حاطط الموبايل في التلاجة؟ قاله عشان الرسايل توصل ساقعة.",
             "واحد راح للدكتور قاله يا دكتور أنا بنسى كتير. الدكتور قاله من إمتى؟ قاله من إمتى إيه؟"],
            null),
        new(P(@"(?:الجو|الطقس|الحر|البرد|المطر|الأخبار|الاخبار|الماتش|البورص[هة]|الدولار|النت|انترنت|إنترنت)"),
            ["والله معرفش، أنا شغال محلي من غير نت، بس أقدر أقولك أي حاجة من بيانات شغلك.",
             "دي معرفهاش للأسف، أنا شغال من غير نت. بس لو عايز حاجة من الداتا بيز أنا موجود."],
            null),
    ];

    // Detects when Whisper heard a question directed at the system/project/data, even if a noun was misheard (e.g. "إيه الكامات اللي في المشروع؟")
    private static readonly Regex UnclearSystemQuestionPattern = P(
        @"(?:\b(?:في|بـ|ب|داخل|جوه|من)\s*(?:ال)?(?:مشروع|سيستم|نظام|داتا\s*بيز|داتابيز|قاعدة\s*البيانات|برنامج|شركة|شغل)\b|\b(?:عندنا|عندك|موجود\s+عندنا|موجود\s+عندك)\b|^\s*(?:إيه|ايه|قولي|هات|وريني|عرفني)\s+(?:ال|كل))");

    /// <summary>A hand-written reply for a common non-data topic ("أنا تعبان", "قولي نكتة", "الجو عامل إيه؟"), or null.</summary>
    public static string? TryTopicReply(string utterance)
    {
        foreach (var topic in MoodTopics)
        {
            if (topic.Pattern.IsMatch(utterance))
                return topic.Replies[Interlocked.Increment(ref _rotation) % topic.Replies.Length];
        }
        return null;
    }

    /// <summary>
    /// Clear, reliable Egyptian reply when an utterance is not matched to any database table/entity.
    /// Avoids calling small 3B LLMs for open-ended Arabic chit-chat (which causes incoherent word-salad hallucinations
    /// and evicts the cached SQL prompt from Ollama's memory).
    /// </summary>
    public static string FallbackConversationalReply(string utterance)
    {
        if (UnclearSystemQuestionPattern.IsMatch(utterance))
        {
            string[] clarifications =
            [
                "معلش مسمعتش الكلمة كويس، تقصد إيه بالظبط من اللي في السيستم؟ ممكن تقولي السؤال تاني؟",
                "معلش الصوت مكانش واضح في الكلمة دي، ممكن تعيد سؤالك تاني بهدوء؟"
            ];
            return clarifications[Interlocked.Increment(ref _rotation) % clarifications.Length];
        }

        string[] fallbacks =
        [
            "معلش مفهمتش قصدك كويس، أنا متخصص في بيانات السيستم عندك. تحب أعرفلك حاجة منها؟",
            "أنا معاك، لو عايز تسأل عن أي حاجة في الداتا بيز قولي وأنا أجيبهالك على طول."
        ];
        return fallbacks[Interlocked.Increment(ref _rotation) % fallbacks.Length];
    }

    /// <summary>When the model's free reply looks broken (foreign letters, dialect hallucinations, word salad), say something safe instead.</summary>
    public static string SafeChatReply(string modelReply)
    {
        var words = modelReply.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        bool looksBroken = words.Length < 4 ||
                           words.Length > 26 ||
                           Regex.IsMatch(modelReply, @"[A-Za-z]{3,}") ||
                           Regex.IsMatch(modelReply, @"\b(?:هلا|شو|بدك|هيك|هأكيل|إنتي\s+في\s+نص|هاتي\s+ليه)\b") ||
                           Regex.Matches(modelReply, @"\p{IsArabic}").Count < modelReply.Length / 2;
        if (!looksBroken)
            return modelReply;

        string[] fallbacks =
        [
            "معلش مفهمتش قصدك كويس، تحب أعرفلك حاجة من بيانات السيستم عندك؟",
            "أنا معاك، لو عايز أي حاجة من الداتا بيز قولي وأنا أجيبهالك على طول.",
        ];
        return fallbacks[Interlocked.Increment(ref _rotation) % fallbacks.Length];
    }

    private static readonly Regex TimeQuestion = P(@"(?:الساع[هة]\s+(?:كام|كم)|(?:كام|كم)\s+الساع[هة])");
    private static readonly Regex DateQuestion = P(@"(?:النهارده|انهارده|اليوم)\s+(?:كام|يوم\s+(?:إيه|ايه))|(?:التاريخ|تاريخ\s+النهارده)\s*(?:كام|إيه|ايه)?|إحنا\s+في\s+يوم\s+(?:إيه|ايه)|احنا\s+في\s+يوم\s+(?:إيه|ايه)");

    private static readonly string[] EgyptianDays = ["الحد", "الاتنين", "التلات", "الأربع", "الخميس", "الجمعة", "السبت"];
    private static readonly string[] EgyptianMonths = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"];

    /// <summary>Time / date from this computer's clock (the model would just invent them).</summary>
    private static string? TryClockReply(string text)
    {
        var now = DateTime.Now;
        if (TimeQuestion.IsMatch(text))
        {
            int hour12 = now.Hour % 12 == 0 ? 12 : now.Hour % 12;
            string part = now.Hour switch { < 12 => "الصبح", < 16 => "الضهر", < 19 => "العصر", _ => "بالليل" };
            string minutes = now.Minute switch
            {
                0 => "",
                15 => " وربع",
                30 => " ونص",
                45 => " إلا ربع",
                _ => $" و{now.Minute} دقيقة"
            };
            if (now.Minute == 45) hour12 = hour12 % 12 + 1;
            return $"الساعة دلوقتي {hour12}{minutes} {part}.";
        }

        if (DateQuestion.IsMatch(text))
            return $"النهارده {EgyptianDays[(int)now.DayOfWeek]}، {now.Day} {EgyptianMonths[now.Month - 1]} {now.Year}.";

        return null;
    }

    public static string? TryReply(string utterance, out string? greetingPrefix)
    {
        greetingPrefix = null;
        var text = Regex.Replace(utterance, @"[؟?!.،,]", " ").Trim();
        if (text.Length == 0)
            return null;

        if (TryClockReply(text) is { } clock)
            return clock;

        Topic? matched = null;
        var rest = text;
        foreach (var topic in Topics)
        {
            if (!topic.Pattern.IsMatch(rest))
                continue;
            matched ??= topic;
            rest = topic.Pattern.Replace(rest, " ");
        }

        if (matched == null)
            return null;

        rest = Filler.Replace(rest, " ");
        var leftWords = rest.Split(' ', StringSplitOptions.RemoveEmptyEntries);

        // Nothing else was said -> small talk only ("الجو عامل إيه؟" keeps "الجو", so it is NOT "how are you")
        if (leftWords.Length == 0)
        {
            var replies = matched.Replies;
            return replies[Interlocked.Increment(ref _rotation) % replies.Length];
        }

        // Something else follows (probably a real question): only keep a short greeting for it
        greetingPrefix = matched.ShortReply;
        return null;
    }
}
