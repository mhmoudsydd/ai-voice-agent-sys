using System.IO;
using System.Text;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Ai_Voice_Agent_Floating.Services;

/// <summary>
/// Converts Egyptian Arabic text into Egyptian Colloquial IPA WITH short &amp; long vowels (including Egyptian eː and oː).
/// Supports:
///   - "tashkeel-v2": Studio Egyptian Colloquial lexicon + preserved ة/أ/إ/آ + proper -a / -u endings + libtashkeel fallback.
///   - "tashkeel-v1": Legacy compatibility for older checkpoints.
/// MUST stay 100% identical to to_egyptian_ipa() in VoiceTraining/train_piper_egyptian.ipynb.
/// </summary>
public sealed class EgyptianPhonemizer : IDisposable
{
    public const string Version = "tashkeel-v2";
    public const string LegacyVersion = "tashkeel-v1";

    private const char Shadda = 'ّ', Sukun = 'ْ', TanweenFath = 'ً', Tatweel = 'ـ';
    private const string Digits = "0123456789٠١٢٣٤٥٦٧٨٩";
    private static readonly HashSet<char> Diacritics = ['ً', 'ٌ', 'ٍ', 'َ', 'ُ', 'ِ', 'ّ', 'ْ'];
    private static readonly HashSet<char> SunLetters = [.. "تثدذرزسشصضطظلن"];
    private static readonly Dictionary<char, string> Vowels = new() { ['َ'] = "a", ['ِ'] = "i", ['ُ'] = "u" };

    private static readonly Dictionary<char, string> Consonants = new()
    {
        ['ء'] = "ʔ", ['أ'] = "ʔ", ['إ'] = "ʔ", ['ؤ'] = "ʔ", ['ئ'] = "ʔ", ['ب'] = "b", ['ت'] = "t", ['ث'] = "s", ['ج'] = "ɡ",
        ['ح'] = "ħ", ['خ'] = "x", ['د'] = "d", ['ذ'] = "z", ['ر'] = "r", ['ز'] = "z", ['س'] = "s", ['ش'] = "ʃ", ['ص'] = "sˤ",
        ['ض'] = "dˤ", ['ط'] = "tˤ", ['ظ'] = "zˤ", ['ع'] = "ʕ", ['غ'] = "ɣ", ['ف'] = "f", ['ق'] = "ʔ", ['ك'] = "k", ['ل'] = "l",
        ['م'] = "m", ['ن'] = "n", ['ه'] = "h", ['و'] = "w", ['ي'] = "j", ['پ'] = "b", ['چ'] = "ɡ", ['ڤ'] = "v",
    };

    private static readonly Dictionary<char, string> Punctuation = new()
    {
        ['،'] = ",", [','] = ",", ['؟'] = "?", ['?'] = "?", ['.'] = ".", ['!'] = "!", ['؛'] = ",", [':'] = ",", ['-'] = " ",
    };

    // High-frequency Egyptian colloquial vocabulary where MSA libtashkeel guesses wrong Fusha vowels.
    // Keys keep ة vs ه distinct so "منه" (minnu) never collides with "منة" (manna); أ/إ/آ are folded to ا via FoldHamza.
    private static readonly Dictionary<string, string> EgyptianLexicon = BuildEgyptianLexicon();

    private static Dictionary<string, string> BuildEgyptianLexicon()
    {
        var raw = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            // Interrogatives, demonstratives, pronouns & particles (pure Cairene Egyptian)
            ["ايه"] = "ʔeː", ["إيه"] = "ʔeː", ["ليه"] = "leː", ["فين"] = "feːn", ["منين"] = "mineːn",
            ["ازاي"] = "izzaːj", ["ازيك"] = "izzajjak", ["ازيكم"] = "izzajjukum", ["امتى"] = "ʔimta", ["امتي"] = "ʔimta",
            ["كام"] = "kaːm", ["كم"] = "kaːm", ["مين"] = "miːn", ["انهي"] = "ʔanhi", ["انهو"] = "ʔanhu",
            ["ده"] = "da", ["دي"] = "di", ["دول"] = "doːl", ["ديه"] = "dijja",
            ["كده"] = "kida", ["كدة"] = "kida", ["اهو"] = "ʔahu", ["اهي"] = "ʔahi",
            ["انا"] = "ʔana", ["انت"] = "ʔinta", ["انتي"] = "ʔinti", ["انتوا"] = "ʔintu", ["احنا"] = "ʔiħna",
            ["هو"] = "huwwa", ["هي"] = "hijja", ["هم"] = "humma", ["هما"] = "humma",
            ["اللي"] = "illi", ["الي"] = "illi", ["عشان"] = "ʕaʃaːn", ["علشان"] = "ʕalaʃaːn",
            ["بتاع"] = "bitaːʕ", ["بتاعة"] = "bitaːʕa", ["بتاعك"] = "bitaːʕak", ["بتاعتي"] = "bitaːʕti",
            ["بتاعه"] = "bitaːʕu", ["بتاعتها"] = "bitaːʕitha", ["بتاعنا"] = "bitaːʕna", ["بتوع"] = "bituːʕ",
            ["مش"] = "miʃ", ["مفيش"] = "mafiːʃ", ["مافيش"] = "mafiːʃ", ["ملقتش"] = "malaʔitʃ", ["مالقيتش"] = "malaʔitʃ",
            ["معندكش"] = "maʕandakʃ", ["معندناش"] = "maʕandinaːʃ", ["معنديش"] = "maʕandiːʃ", ["مقدرش"] = "maʔdarʃ",
            ["معرفش"] = "maʕrafʃ", ["مفهمتش"] = "mafhimtiʃ", ["متتأخرش"] = "matitʔaxxarʃ", ["متقلقش"] = "matiʔlaʔʃ",
            ["ولا"] = "wala", ["لو"] = "law", ["او"] = "ʔaw", ["بس"] = "bas", ["كمان"] = "kamaːn",
            ["برضو"] = "bardˤu", ["بردو"] = "bardˤu", ["برضه"] = "bardˤu", ["خالص"] = "xaːlisˤ",
            ["اوي"] = "ʔawi", ["جدا"] = "ɡiddan", ["جداً"] = "ɡiddan", ["طبعا"] = "tˤabʕan", ["طبعاً"] = "tˤabʕan",
            ["فعلا"] = "fiʕlan", ["فعلاً"] = "fiʕlan", ["مثلا"] = "masalan", ["مثلاً"] = "masalan",
            ["تقريبا"] = "taʔriːban", ["تقريباً"] = "taʔriːban", ["حاليا"] = "ħaːlijjan", ["حالياً"] = "ħaːlijjan",
            ["دلوقتي"] = "dilwaʔti", ["النهارده"] = "innahaːrda", ["النهاردة"] = "innahaːrda",
            ["امبارح"] = "imbaːriħ", ["بكرة"] = "bukra", ["بكره"] = "bukra", ["بعدين"] = "baʕdeːn",
            ["طيب"] = "tˤajjib", ["طب"] = "tˤab", ["ماشي"] = "maːʃi", ["تمام"] = "tamaːm", ["خلاص"] = "xalaːsˤ",
            ["معلش"] = "maʕaliʃʃ", ["اهلا"] = "ʔahlan", ["أهلاً"] = "ʔahlan", ["سهلا"] = "sahlan", ["مرحبا"] = "marħaba",
            ["شكرا"] = "ʃukran", ["شكراً"] = "ʃukran", ["عفوا"] = "ʕafwan", ["آه"] = "ʔaːh", ["ايوه"] = "ʔajwa", ["ايوة"] = "ʔajwa",
            ["لأ"] = "laʔ", ["لا"] = "laː", ["يا"] = "ja", ["فندم"] = "fandim", ["حضرتك"] = "ħadˤritak",

            // Everyday Egyptian verbs & conversational helpers
            ["عايز"] = "ʕaːjiz", ["عايزة"] = "ʕaːjza", ["عايزين"] = "ʕajziːn", ["عاوز"] = "ʕaːwiz", ["محتاج"] = "miħtaːɡ",
            ["عندك"] = "ʕandak", ["عندنا"] = "ʕandina", ["عندي"] = "ʕandi", ["عنده"] = "ʕandu", ["عندها"] = "ʕandaha", ["عندهم"] = "ʕanduhum",
            ["فيه"] = "fiː", ["فيها"] = "fiːha", ["فيهم"] = "fiːhum", ["في"] = "fi",
            ["منه"] = "minnu", ["منها"] = "minha", ["منهم"] = "minhum", ["من"] = "min", ["عن"] = "ʕan", ["على"] = "ʕala", ["علي"] = "ʕala",
            ["ليه"] = "leː", ["ليها"] = "liːha", ["ليهم"] = "liːhum", ["معاه"] = "maʕaː", ["معاها"] = "maʕaːha", ["معاك"] = "maʕaːk", ["معانا"] = "maʕaːna",
            ["بص"] = "busˤsˤ", ["شوف"] = "ʃuːf", ["قولي"] = "ʔulli", ["قول"] = "ʔuːl", ["اسأل"] = "isʔal", ["اسألني"] = "isʔalni",
            ["استنى"] = "istanna", ["ثانية"] = "sanja", ["لحظة"] = "laħzˤa", ["دقيقة"] = "diʔiːʔa", ["دقايق"] = "daʔaːjiʔ",
            ["موجود"] = "mawɡuːd", ["موجودة"] = "mawɡuːda", ["موجودين"] = "mawɡudiːn",
            ["مسجل"] = "mitsaɡɡil", ["مسجلة"] = "mitsaɡɡila", ["مسجلين"] = "mitsaɡɡiliːn",
            ["شغال"] = "ʃaɣɣaːl", ["شغالة"] = "ʃaɣɣaːla", ["شغالين"] = "ʃaɣɣaliːn", ["عطلان"] = "ʕatˤlaːn", ["عطلانة"] = "ʕatˤlaːna",
            ["مقفول"] = "maʔfuːl", ["مقفولة"] = "maʔfuːla", ["مفتوح"] = "maftuːħ", ["مفتوحة"] = "maftuːħa",
            ["جاهز"] = "ɡaːhiz", ["جاهزة"] = "ɡaːhza", ["كويس"] = "kuwajjis", ["كويسة"] = "kuwajjisa",
            ["كتير"] = "kitiːr", ["قليل"] = "ʔulajjil", ["شوية"] = "ʃuwajja", ["كبير"] = "kibiːr", ["كبيرة"] = "kibiːra", ["صغير"] = "sˤuɣajjar", ["صغيرة"] = "sˤuɣajjara",
            ["جديد"] = "ɡidiːd", ["جديدة"] = "ɡidiːda", ["قديم"] = "ʔadiːm", ["قديمة"] = "ʔadiːma",
            ["اول"] = "ʔawwil", ["تاني"] = "taːni", ["تانية"] = "tanja", ["تالت"] = "taːlit", ["رابع"] = "raːbiʕ", ["خامس"] = "xaːmis", ["اخر"] = "ʔaːxir", ["آخر"] = "ʔaːxir",
            ["اكتر"] = "ʔaktar", ["أكثر"] = "ʔaktar", ["اقل"] = "ʔaʔall", ["اعلى"] = "ʔaʕla", ["اغلى"] = "ʔaɣla", ["ارخص"] = "ʔarxasˤ", ["احسن"] = "ʔaħsan",
            ["فوق"] = "foːʔ", ["تحت"] = "taħt", ["جوه"] = "ɡuwwa", ["بره"] = "barra", ["برة"] = "barra", ["قدام"] = "ʔuddaːm", ["ورا"] = "wara", ["جنب"] = "ɡamb", ["بين"] = "beːn",
            ["غير"] = "ɣeːr", ["خير"] = "xeːr", ["الخير"] = "ilxeːr", ["صباح"] = "sˤabaːħ", ["مساء"] = "masaːʔ", ["الفل"] = "ilfull", ["النور"] = "innuːr",
            ["ليل"] = "leːl", ["الليل"] = "illeːl", ["بالليل"] = "billeːl", ["الصبح"] = "isˤsˤubħ", ["الضهر"] = "idˤdˤuhr",
            ["يوم"] = "joːm", ["اليوم"] = "iljoːm", ["ايام"] = "ʔajjaːm", ["اسبوع"] = "ʔusbuːʕ", ["شهر"] = "ʃahr", ["شهور"] = "ʃuhuːr", ["سنة"] = "sana", ["سنين"] = "siniːn",
            ["الساعة"] = "issaːʕa", ["ساعة"] = "saːʕa", ["ساعتين"] = "saʕteːn", ["ساعات"] = "saːʕaːt",
            ["السبت"] = "issabt", ["الحد"] = "ilħadd", ["الأحد"] = "ilħadd", ["الاتنين"] = "ilitneːn", ["التلات"] = "ittalaːt", ["الأربع"] = "ilʔarbaʕ", ["الخميس"] = "ilxamiːs", ["الجمعة"] = "ilɡumʕa",

            // Egyptian numbers, fractions & currency
            ["صفر"] = "sˤifr", ["زيرو"] = "ziːru",
            ["واحد"] = "waːħid", ["واحدة"] = "waħda", ["واحده"] = "waħda",
            ["اتنين"] = "itneːn", ["تلاتة"] = "talaːta", ["ثلاثة"] = "talaːta", ["تلات"] = "talat", ["ثلاث"] = "talat",
            ["اربعة"] = "ʔarbaʕa", ["اربع"] = "ʔarbaʕ",
            ["خمسة"] = "xamsa", ["خمس"] = "xamas",
            ["ستة"] = "sitta", ["ست"] = "sitt",
            ["سبعة"] = "sabʕa", ["سبع"] = "sabaʕ",
            ["تمنية"] = "tamanja", ["ثمانية"] = "tamanja", ["تمن"] = "taman",
            ["تسعة"] = "tisʕa", ["تسع"] = "tisaʕ",
            ["عشرة"] = "ʕaʃara", ["عشر"] = "ʕaʃar",
            ["حداشر"] = "ħidaːʃar", ["اتناشر"] = "itnaːʃar", ["تلاتاشر"] = "talattaːʃar", ["اربعتاشر"] = "ʔarbaʕtaːʃar",
            ["خمستاشر"] = "xamastaːʃar", ["ستاشر"] = "sittaːʃar", ["سبعتاشر"] = "sabaʕtaːʃar", ["تمنتاشر"] = "tamantaːʃar", ["تسعتاشر"] = "tisaʕtaːʃar",
            ["عشرين"] = "ʕiʃriːn", ["تلاتين"] = "talaːtiːn", ["اربعين"] = "ʔarbiʕiːn", ["خمسين"] = "xamsiːn",
            ["ستين"] = "sittiːn", ["سبعين"] = "sabʕiːn", ["تمانين"] = "tamaːniːn", ["تسعين"] = "tisʕiːn",
            ["مية"] = "mijja", ["مائة"] = "mijja", ["ميتين"] = "miteːn",
            ["تلتمية"] = "tultumijja", ["ربعمية"] = "rubʕumijja", ["خمسمية"] = "xumsumijja",
            ["ستمية"] = "suttumijja", ["سبعمية"] = "subʕumijja", ["تمنمية"] = "tumnumijja", ["تسعمية"] = "tusʕumijja",
            ["الف"] = "ʔalf", ["الفين"] = "ʔalfeːn", ["تلاف"] = "talaːf", ["آلاف"] = "ʔalaːf",
            ["مليون"] = "miljoːn", ["مليونين"] = "miljoːneːn", ["ملايين"] = "malajiːn",
            ["مليار"] = "miljaːr", ["مليارين"] = "miljaːreːn", ["مليارات"] = "miljaːraːt",
            ["نص"] = "nusˤsˤ", ["ونص"] = "winusˤsˤ", ["ربع"] = "rubʕ", ["وربع"] = "wirubʕ", ["تلت"] = "tilt", ["فاصلة"] = "fasˤla",
            ["المية"] = "ilmijja", ["جنيه"] = "ɡineː", ["قرش"] = "ʔirʃ", ["قروش"] = "ʔuruːʃ", ["دولار"] = "dulaːr",

            // Universal database / business / clinic / school / ERP nouns in Egyptian colloquial
            ["السيستم"] = "issistim", ["سيستم"] = "sistim", ["داتا"] = "daːta", ["بيز"] = "beːz", ["الداتا"] = "iddaːta",
            ["بيانات"] = "bajanaːt", ["البيانات"] = "ilbajanaːt", ["قاعدة"] = "ʔaʕda", ["جدول"] = "ɡadwal", ["جداول"] = "ɡadaːwil",
            ["اجمالي"] = "ʔiɡmaːli", ["الإجمالي"] = "ilʔiɡmaːli", ["الاجمالي"] = "ilʔiɡmaːli",
            ["متوسط"] = "mutawassitˤ", ["المتوسط"] = "ilmutawassitˤ", ["مجموع"] = "maɡmuːʕ", ["عدد"] = "ʕadad", ["العدد"] = "ilʕadad",
            ["مبيعات"] = "mabiʕaːt", ["المبيعات"] = "ilmabiʕaːt", ["مشتريات"] = "muʃtarajaːt", ["المشتريات"] = "ilmuʃtarajaːt",
            ["ايرادات"] = "ʔiradaːt", ["الإيرادات"] = "ilʔiradaːt", ["مصاريف"] = "masˤariːf", ["المصاريف"] = "ilmasˤariːf",
            ["ارباح"] = "ʔarbaːħ", ["الأرباح"] = "ilʔarbaːħ", ["حساب"] = "ħisaːb", ["الحساب"] = "ilħisaːb", ["حسابات"] = "ħisabaːt",
            ["سعر"] = "siʕr", ["السعر"] = "issiʕr", ["سعره"] = "siʕru", ["سعرها"] = "siʕraha", ["اسعار"] = "ʔasʕaːr", ["الأسعار"] = "ilʔasʕaːr",
            ["تمن"] = "taman", ["تمنه"] = "tamanu", ["تكلفة"] = "taklifa", ["تكلفته"] = "takliftu", ["خصم"] = "xasˤm", ["الخصم"] = "ilxasˤm",
            ["فاتورة"] = "fatuːra", ["الفاتورة"] = "ilfatuːra", ["فاتورتين"] = "faturteːn", ["فواتير"] = "fawatiːr", ["الفواتير"] = "ilfawatiːr",
            ["طلب"] = "tˤalab", ["طلبين"] = "tˤalabeːn", ["طلبات"] = "tˤalabaːt", ["الطلبات"] = "itˤtˤalabaːt", ["طلبية"] = "tˤalabijja", ["طلبيات"] = "tˤalabijjaːt",
            ["اوردر"] = "ʔordar", ["اوردرات"] = "ʔordaraːt",
            ["منتج"] = "muntaɡ", ["المنتج"] = "ilmuntaɡ", ["منتجين"] = "muntaɡeːn", ["منتجات"] = "muntaɡaːt", ["المنتجات"] = "ilmuntaɡaːt",
            ["صنف"] = "sˤanf", ["الصنف"] = "isˤsˤanf", ["صنفين"] = "sˤanfeːn", ["اصناف"] = "ʔasˤnaːf", ["الأصناف"] = "ilʔasˤnaːf",
            ["مخزن"] = "maxzan", ["المخزن"] = "ilmaxzan", ["مخزنين"] = "maxzaneːn", ["مخازن"] = "maxaːzin", ["المخازن"] = "ilmaxaːzin", ["مخزون"] = "maxzuːn", ["المخزون"] = "ilmaxzuːn",
            ["مستودع"] = "mustawdaʕ", ["المستودع"] = "ilmustawdaʕ", ["مستودعين"] = "mustawdaʕeːn", ["مستودعات"] = "mustawdaʕaːt", ["المستودعات"] = "ilmustawdaʕaːt",
            ["فرع"] = "farʕ", ["الفرع"] = "ilfarʕ", ["فرعين"] = "farʕeːn", ["فروع"] = "furuːʕ", ["الفروع"] = "ilfuruːʕ",
            ["عميل"] = "ʕamiːl", ["العميل"] = "ilʕamiːl", ["عميلين"] = "ʕamileːn", ["عملاء"] = "ʕumala", ["العملاء"] = "ilʕumala",
            ["مورد"] = "muwarrid", ["موردين"] = "muwarridiːn", ["الموردين"] = "ilmuwarridiːn",
            ["موظف"] = "muwazˤzˤaf", ["موظفين"] = "muwazˤzˤafiːn", ["الموظفين"] = "ilmuwazˤzˤafiːn", ["مرتب"] = "murattab", ["مرتبات"] = "murattabaːt",
            ["مكنة"] = "makana", ["ماكينة"] = "makana", ["مكينة"] = "makana", ["المكنة"] = "ilmakana", ["الماكينة"] = "ilmakana",
            ["مكنتين"] = "makanteːn", ["ماكينتين"] = "makanteːn", ["مكنات"] = "makanaːt", ["ماكينات"] = "makanaːt", ["المكنات"] = "ilmakanaːt", ["الماكينات"] = "ilmakanaːt",
            ["درج"] = "durɡ", ["الدرج"] = "iddurɡ", ["ادراج"] = "ʔadraːɡ",
            ["دكتور"] = "duktoːr", ["الدكتور"] = "idduktoːr", ["دكتورين"] = "duktoreːn", ["دكاترة"] = "dakatra", ["الدكاترة"] = "iddakatra",
            ["مريض"] = "mariːdˤ", ["المريض"] = "ilmariːdˤ", ["مرضى"] = "mardˤa", ["المرضى"] = "ilmardˤa",
            ["عيادة"] = "ʕijaːda", ["العيادة"] = "ilʕijaːda", ["عيادات"] = "ʕijadaːt", ["العيادات"] = "ilʕijadaːt",
            ["دوا"] = "dawa", ["الدوا"] = "iddawa", ["ادوية"] = "ʔadwija", ["الأدوية"] = "ilʔadwija", ["روشتة"] = "ruʃitta", ["صيدلية"] = "sˤajdalijja",
            ["طالب"] = "tˤaːlib", ["الطالب"] = "itˤtˤaːlib", ["طالبين"] = "tˤalibeːn", ["طلبة"] = "tˤalaba", ["الطلبة"] = "itˤtˤalaba", ["طلاب"] = "tˤullaːb",
            ["مدرس"] = "mudarris", ["مدرسين"] = "mudarrisiːn", ["فصل"] = "fasˤl", ["فصول"] = "fusˤuːl", ["كورس"] = "koːrs", ["كورسات"] = "korsaːt",
            ["قسم"] = "ʔism", ["القسم"] = "ilʔism", ["اقسام"] = "ʔaʔsaːm", ["الأقسام"] = "ilʔaʔsaːm",
            ["مكان"] = "makaːn", ["المكان"] = "ilmakaːn", ["مكانه"] = "makaːnu", ["اماكن"] = "ʔamaːkin", ["الأماكن"] = "ilʔamaːkin",
            ["اسم"] = "ism", ["الاسم"] = "ilʔism", ["اسمه"] = "ismu", ["اسمها"] = "ismaha", ["اسمهم"] = "ismuhum", ["اسامي"] = "ʔasaːmi", ["اساميهم"] = "ʔasamiːhum", ["اسماءهم"] = "ʔasmaːʔhum", ["أسماءهم"] = "ʔasmaːʔhum",
            ["كله"] = "kullu", ["كلها"] = "kullaha", ["كلهم"] = "kulluhum", ["كل"] = "kull",
            ["الشيخ"] = "iʃʃeːx", ["شيخ"] = "ʃeːx", ["زايد"] = "zaːjid", ["الدور"] = "iddoːr", ["دور"] = "doːr",
            ["الصوتي"] = "isˤsˤoːti", ["صوتي"] = "sˤoːti", ["صوت"] = "sˤoːt", ["الصوت"] = "isˤsˤoːt",
            ["الأرضي"] = "ilʔardˤi", ["الرئيسي"] = "irraʔiːsi", ["الإداري"] = "ilʔidaːri",
            ["بيت"] = "beːt", ["البيت"] = "ilbeːt", ["عين"] = "ʕeːn", ["زيت"] = "zeːt", ["صيف"] = "sˤeːf", ["عيش"] = "ʕeːʃ",
            ["ميه"] = "majja", ["الميه"] = "ilmajja", ["شاي"] = "ʃaːj", ["قهوة"] = "ʔahwa",

            // Assistant conversational & clarification words for crystal-clear Egyptian pronunciation
            ["مشروع"] = "maʃruːʕ", ["المشروع"] = "ilmaʃruːʕ", ["شركة"] = "ʃirka", ["الشركة"] = "iʃʃirka",
            ["نظام"] = "nizˤaːm", ["النظام"] = "innizˤaːm", ["برنامج"] = "barnaːmiɡ", ["البرنامج"] = "ilbarnaːmiɡ",
            ["شغل"] = "ʃuɣl", ["الشغل"] = "iʃʃuɣl", ["شغلك"] = "ʃuɣlak", ["بياناتك"] = "bajanaːtak",
            ["سؤال"] = "suʔaːl", ["السؤال"] = "issuʔaːl", ["سؤالك"] = "suʔaːlak", ["اسئلة"] = "ʔasʔila",
            ["اجابة"] = "ʔiɡaːba", ["إجابة"] = "ʔiɡaːba", ["رد"] = "radd", ["الرد"] = "irradd",
            ["كلمة"] = "kilma", ["الكلمة"] = "ilkilma", ["كلام"] = "kalaːm", ["الكلام"] = "ilkalaːm",
            ["حاجة"] = "ħaːɡa", ["حاجات"] = "ħaɡaːt", ["الحاجات"] = "ilħaɡaːt",
            ["مسمعتش"] = "masimiʕtiʃ", ["سمعت"] = "simiʕt", ["سمعتك"] = "simiʕtak", ["سامعك"] = "saːmʕak", ["سامعني"] = "samiʕni",
            ["تقصد"] = "tuʔsˤud", ["قصدك"] = "ʔasˤdak", ["فاهمك"] = "faːhmak", ["فهمت"] = "fihimt", ["مفهوم"] = "mafhuːm",
            ["بالظبط"] = "bizzˤabtˤ", ["بالضبط"] = "bizzˤabtˤ", ["واضح"] = "waːdˤiħ", ["واضحة"] = "waːdˤħa",
            ["ممكن"] = "mumkin", ["تعيد"] = "tiʕiːd", ["تقولهالي"] = "tiʔulhaːli", ["تقولها"] = "tiʔuːlha", ["تقولي"] = "tiʔulli",
            ["اقدر"] = "ʔaʔdar", ["اساعدك"] = "ʔasaːʕdak", ["اعرفلك"] = "ʔaʕraflak", ["اجيبهالك"] = "ʔaɡibhaːlak", ["اجيبلك"] = "ʔaɡiblak",
            ["تحت"] = "taħt", ["امرك"] = "ʔamrak", ["نورت"] = "nawwart", ["تفضل"] = "itfadˤdˤal", ["اتفضل"] = "itfadˤdˤal",
            ["تحب"] = "tiħibb", ["جرب"] = "ɡarrab", ["تسألني"] = "tisʔalni", ["تسأل"] = "tisʔal",

            // Copies, editions, tech devices, brands & loanwords (where Classical libtashkeel guesses wrong Fusha vowels)
            ["نسخة"] = "nusxa", ["نسختين"] = "nusxiteːn", ["نسخ"] = "nusax",
            ["اصدار"] = "ʔisˤdaːr", ["اصدارات"] = "ʔisˤdaraːt", ["تحديث"] = "taħdiːs", ["تحديثات"] = "taħdisaːt",
            ["رخصة"] = "ruxsˤa", ["رخصتين"] = "ruxsˤiteːn", ["رخص"] = "ruxasˤ",
            ["تطبيق"] = "tatˤbiːʔ", ["تطبيقات"] = "tatˤbiʔaːt", ["برمجيات"] = "barmaɡijjaːt",
            ["احتياطية"] = "iħtijatˤijja", ["احتياطي"] = "iħtijaːtˤi", ["اصلية"] = "ʔasˤlijja", ["اصلي"] = "ʔasˤli",
            ["تابلت"] = "tablit", ["تابلتات"] = "tablitaːt",
            ["لابتوب"] = "labtob", ["لابتوبات"] = "labtobaːt", ["كمبيوتر"] = "kumbjuːtar", ["كمبيوترات"] = "kumbjutaraːt",
            ["موبايل"] = "mobaːjl", ["موبايلات"] = "mobajlaːt", ["تليفون"] = "tilifoːn", ["تليفونات"] = "tilifonaːt",
            ["ايفون"] = "ʔajfoːn", ["آيفون"] = "ʔajfoːn", ["اندرويد"] = "ʔandrojd",
            ["ويندوز"] = "windoz", ["اوفيس"] = "ʔofis", ["لينكس"] = "liniks", ["ماك"] = "maːk",
            ["سامسونج"] = "samsunɡ", ["شاومي"] = "ʃawmi", ["اوبو"] = "ʔobbo", ["ريلمي"] = "rilmi", ["هواوي"] = "hawaːwi",
            ["ديل"] = "del", ["لينوفو"] = "linoːfo", ["اتش"] = "ʔitʃ", ["ابل"] = "ʔabil", ["سوني"] = "soːni", ["توشيبا"] = "toʃiːba",
            ["سيرفر"] = "serfar", ["سيرفرات"] = "serfaraːt", ["راوتر"] = "rawtar", ["راوترات"] = "rawtaraːt",
            ["سويتش"] = "switʃ", ["تاتش"] = "tatʃ", ["شاشة"] = "ʃaːʃa", ["شاشتين"] = "ʃaʃteːn", ["شاشات"] = "ʃaʃaːt",
            ["كيبورد"] = "kiboːrd", ["ماوس"] = "maws", ["سماعة"] = "sammaːʕa", ["سماعات"] = "sammaʕaːt",
            ["شاحن"] = "ʃaːħin", ["شواحن"] = "ʃawaːħin", ["بطارية"] = "batˤtˤarijja", ["بطاريات"] = "batˤtˤarijjaːt",
            ["كابل"] = "kabl", ["كابلات"] = "kablaːt", ["فلاشة"] = "flaːʃa", ["فلاشات"] = "flaʃaːt",
            ["هارد"] = "hard", ["رام"] = "raːm", ["رامات"] = "ramaːt", ["كارت"] = "kart", ["كروت"] = "kuruːt",
            ["طابعة"] = "tˤabʕa", ["طابعات"] = "tˤabʕaːt", ["برنتر"] = "brintar", ["سكانر"] = "skanar",
            ["كاميرا"] = "kamira", ["كاميرات"] = "kamiraːt", ["باركود"] = "barkoːd", ["كاشير"] = "kaʃiːr",
            ["فودافون"] = "fodafoːn", ["اتصالات"] = "ittisˤalaːt", ["اورانج"] = "ʔoranɡ", ["باقة"] = "baːʔa", ["باقات"] = "baʔaːt",

            // Universal retail, packaging, medical & property nouns with Egyptian vowels / broken plurals
            ["علبة"] = "ʕilba", ["علبتين"] = "ʕilbiteːn", ["علب"] = "ʕilab",
            ["كرتونة"] = "kartoːna", ["كرتونتين"] = "kartunteːn", ["كراتين"] = "karatiːn",
            ["ازازة"] = "ʔizaːza", ["زجاجة"] = "ʔizaːza", ["ازايز"] = "ʔazaːjiz",
            ["كيس"] = "kiːs", ["اكياس"] = "ʔakjaːs", ["باكيت"] = "bakit",
            ["قطعة"] = "ʔitˤʕa", ["قطعتين"] = "ʔitˤʕiteːn", ["قطع"] = "ʔitˤaʕ",
            ["وحدة"] = "wiħda", ["وحدتين"] = "wiħditeːn", ["وحدات"] = "wiħdaːt",
            ["جهاز"] = "ɡihaːz", ["جهازين"] = "ɡihazeːn", ["اجهزة"] = "ʔaɡhiza",
            ["غرفة"] = "ɣurfa", ["غرفتين"] = "ɣurfiteːn", ["غرف"] = "ɣuraf",
            ["اوضة"] = "ʔoːdˤa", ["اوضتين"] = "ʔodˤteːn", ["اوض"] = "ʔuwadˤ",
            ["شقة"] = "ʃaʔʔa", ["شقتين"] = "ʃaʔʔiteːn", ["شقق"] = "ʃuʔaʔ",
            ["شنطة"] = "ʃantˤa", ["شنطتين"] = "ʃantˤiteːn", ["شنط"] = "ʃunatˤ",
            ["بيبسي"] = "bibsi", ["شيبسي"] = "ʃibsi", ["فانتا"] = "fanta", ["سبرايت"] = "isbrajt",
            ["كوكاكولا"] = "kokakoːla", ["نسكافيه"] = "niskafeː", ["اوريو"] = "ʔorjo", ["مولتو"] = "molto",
            ["بيع"] = "beːʕ", ["البيع"] = "ilbeːʕ", ["شراء"] = "ʃira", ["اشتراك"] = "iʃtiraːk", ["اشتراكات"] = "iʃtirakaːt",
        };

        var dict = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var (k, v) in raw)
        {
            dict[k] = v;
            dict[FoldHamza(k)] = v;
        }
        return dict;
    }

    private static string FoldHamza(string s) =>
        s.Replace('أ', 'ا').Replace('إ', 'ا').Replace('آ', 'ا').Replace('ٱ', 'ا');

    private readonly InferenceSession _session;
    private readonly Dictionary<char, long> _inputIds;
    private readonly Dictionary<long, string> _targets;
    private readonly long _noHint;
    private readonly string _version;

    /// <param name="tashkeelDir">Folder with model.onnx, input_id_map.json, target_id_map.json, hint_id_map.json</param>
    public EgyptianPhonemizer(string tashkeelDir, string version = Version)
    {
        _version = version;
        static Dictionary<string, long> Load(string path) =>
            JsonSerializer.Deserialize<Dictionary<string, long>>(File.ReadAllText(path, Encoding.UTF8))!;

        _inputIds = Load(Path.Combine(tashkeelDir, "input_id_map.json")).ToDictionary(p => p.Key[0], p => p.Value);
        _targets = Load(Path.Combine(tashkeelDir, "target_id_map.json")).ToDictionary(p => p.Value, p => p.Key == "_" ? "" : p.Key);
        _noHint = Load(Path.Combine(tashkeelDir, "hint_id_map.json"))[""];

        var options = new SessionOptions { IntraOpNumThreads = 1 };
        _session = new InferenceSession(Path.Combine(tashkeelDir, "model.onnx"), options);
    }

    /// <summary>Legacy v1 normalization (ة -> ه, أ/إ/آ -> ا).</summary>
    public static string NormalizeLikeTrainingData(string text)
    {
        var sb = new StringBuilder(text.Normalize(NormalizationForm.FormC));
        sb.Replace('ة', 'ه').Replace('أ', 'ا').Replace('إ', 'ا').Replace('آ', 'ا').Replace('ٱ', 'ا');
        return sb.ToString();
    }

    public string ToIpa(string text)
    {
        if (_version == LegacyVersion)
            return ToIpaLegacyV1(text);

        return ToIpaV2(text);
    }

    private string ToIpaV2(string text)
    {
        // 1. Convert English words to Egyptian Arabic letters, keep ة/أ/إ/آ intact for accurate diacritization!
        var prepared = EnglishToArabicLetters(text).Normalize(NormalizationForm.FormC)
            .Replace(Tatweel.ToString(), "")
            .Replace('ٱ', 'ا');

        // 2. Diacritize full sentence for grammatical context
        var diacritized = Diacritize(prepared);

        // 3. Tokenize words & punctuation so construct-state feminine "-ة" before "الـ" ("نسخة الويندوز" -> "nusxit ilwindoz") works naturally
        var tokens = new List<(string Word, string PunctAfter)>();
        var currentWord = new StringBuilder();
        var currentPunct = new StringBuilder();
        foreach (var ch in diacritized)
        {
            if (Punctuation.ContainsKey(ch) || char.IsWhiteSpace(ch))
            {
                if (currentWord.Length > 0)
                {
                    currentPunct.Append(Punctuation.GetValueOrDefault(ch, " "));
                }
            }
            else
            {
                if (currentWord.Length > 0 && currentPunct.Length > 0)
                {
                    tokens.Add((currentWord.ToString(), currentPunct.ToString()));
                    currentWord.Clear();
                    currentPunct.Clear();
                }
                currentWord.Append(ch);
            }
        }
        if (currentWord.Length > 0)
            tokens.Add((currentWord.ToString(), currentPunct.ToString()));

        var output = new StringBuilder();
        for (int idx = 0; idx < tokens.Count; idx++)
        {
            var (diacWord, punctAfter) = tokens[idx];
            var plain = StripDiacritics(diacWord);
            var wordIpa = ConvertWordV2(diacWord);

            // Egyptian construct state (الإضافة):
            // 1. Indefinite feminine noun ending in 'ة' + definite 'الـ' noun ("نسخة الويندوز" -> "nusxit ilwindoz", "ماكينة البيع" -> "makanit ilbeːʕ")
            // 2. Common container/head nouns ("نسخة ويندوز" -> "nusxit windoz", "علبة بيبسي" -> "ʕilbit bibsi", "شاشة تاتش" -> "ʃaːʃit tatʃ"),
            //    while keeping "-a" before feminine adjectives ending in 'ة' ("نسخة احتياطية", "نسخة واحدة") or particles ("في", "من", "بس").
            if (idx + 1 < tokens.Count &&
                plain.Length >= 3 && plain.EndsWith('ة') && !HasDefiniteArticlePrefix(plain) &&
                punctAfter.Trim().Length == 0)
            {
                var nextPlain = StripDiacritics(tokens[idx + 1].Word);
                bool nextHasAl = nextPlain.StartsWith("ال", StringComparison.Ordinal);
                bool isConstructBeforeBareNoun = !nextHasAl &&
                                                 ConstructHeadNouns.Contains(FoldHamza(plain)) &&
                                                 nextPlain.Length >= 3 &&
                                                 !nextPlain.EndsWith('ة') &&
                                                 !NonConstructFollowers.Contains(FoldHamza(nextPlain));
                if (nextHasAl || isConstructBeforeBareNoun)
                {
                    if (wordIpa.EndsWith("aː", StringComparison.Ordinal))
                        wordIpa = wordIpa[..^2] + "it";
                    else if (wordIpa.EndsWith('a'))
                        wordIpa = wordIpa[..^1] + "it";
                }
            }

            output.Append(wordIpa);
            output.Append(punctAfter.Length > 0 ? punctAfter : " ");
        }

        var s = string.Join(' ', output.ToString().Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
        foreach (var p in ",.?!")
            s = s.Replace(" " + p, p.ToString());
        return s;
    }

    private static bool HasDefiniteArticlePrefix(string plain) =>
        plain.StartsWith("ال", StringComparison.Ordinal) ||
        plain.StartsWith("لل", StringComparison.Ordinal) ||
        (plain.Length > 3 && "وبفك".Contains(plain[0]) && plain[1..].StartsWith("ال", StringComparison.Ordinal));

    private static readonly HashSet<string> ConstructHeadNouns = new(StringComparer.Ordinal)
    {
        "نسخة", "ونسخة", "علبة", "وعلبة", "كرتونة", "وكرتونة", "ازازة", "زجاجة", "شنطة",
        "شاشة", "وشاشة", "فاتورة", "وفاتورة", "ماكينة", "مكينة", "مكنة", "باقة", "رخصة"
    };

    private static readonly HashSet<string> NonConstructFollowers = new(StringComparer.Ordinal)
    {
        "في", "من", "على", "علي", "عن", "بس", "كمان", "برضو", "بردو", "برضه", "خالص", "اوي", "جدا", "جداً",
        "دلوقتي", "النهارده", "امبارح", "بكرة", "عندك", "عندنا", "موجود", "مسجل", "شغال", "تاني", "اكتر", "اقل"
    };

    private static string ConvertWordV2(string diacritizedWord)
    {
        var plain = StripDiacritics(diacritizedWord);
        if (TryLookupLexicon(plain, out var lexIpa))
            return lexIpa;

        // Definite article "الـ" on any lexicon stem: "التابلت" -> "ittablit", "النسخة" -> "innusxa", "اللابتوب" -> "illabtob"
        if (plain.Length > 3 && plain.StartsWith("ال", StringComparison.Ordinal) &&
            TryLookupLexicon(plain[2..], out var defStemIpa))
        {
            return ApplyEgyptianDefiniteArticle(plain[2..], defStemIpa);
        }

        // "للـ" + lexicon stem: "للتابلت" -> "littablit", "للعميل" -> "lilʕamiːl"
        if (plain.Length > 3 && plain.StartsWith("لل", StringComparison.Ordinal) &&
            TryLookupLexicon(plain[2..], out var lilStemIpa))
        {
            var withAl = ApplyEgyptianDefiniteArticle(plain[2..], lilStemIpa);
            return "li" + (withAl.StartsWith('i') ? withAl[1..] : withAl);
        }

        // Proclitic و / ب / ف / ك + "الـ" + lexicon stem: "والتابلت" -> "wittablit", "بالنسخة" -> "binnusxa", "والسيستم" -> "wissistim"
        if (plain.Length > 4 && "وبفك".Contains(plain[0]) && plain[1..].StartsWith("ال", StringComparison.Ordinal))
        {
            string? withAl = null;
            if (TryLookupLexicon(plain[3..], out var subStemIpa))
                withAl = ApplyEgyptianDefiniteArticle(plain[3..], subStemIpa);
            else if (TryLookupLexicon(plain[1..], out var fullAlIpa))
                withAl = fullAlIpa;

            if (withAl != null)
            {
                var leadConsonant = Consonants[plain[0]];
                return leadConsonant + (withAl.StartsWith('i') ? withAl : "i" + withAl);
            }
        }

        // Single proclitic prefix و / ب / ف / ل before a known Egyptian lexicon word ("وتابلت" -> "witablit", "ونسخة" -> "winusxa")
        if (plain.Length > 2 && (plain[0] is 'و' or 'ب' or 'ف' or 'ل'))
        {
            var rest = plain[1..];
            if (TryLookupLexicon(rest, out var restIpa) && !rest.StartsWith("ال", StringComparison.Ordinal))
            {
                var prefixIpa = plain[0] switch
                {
                    'و' => "wi",
                    'ب' => "bi",
                    'ل' => "li",
                    _ => "fa"
                };
                return prefixIpa + restIpa;
            }
        }

        return WordToIpaV2(diacritizedWord);
    }

    private static string ApplyEgyptianDefiniteArticle(string arabicStem, string stemIpa)
    {
        if (arabicStem.Length > 0 && SunLetters.Contains(arabicStem[0]) &&
            Consonants.TryGetValue(arabicStem[0], out var sunConsonant))
        {
            return "i" + sunConsonant + stemIpa;
        }
        return "il" + stemIpa;
    }

    private static bool TryLookupLexicon(string plainWord, out string ipa)
    {
        if (EgyptianLexicon.TryGetValue(plainWord, out ipa!))
            return true;
        if (EgyptianLexicon.TryGetValue(FoldHamza(plainWord), out ipa!))
            return true;
        ipa = string.Empty;
        return false;
    }

    private static string StripDiacritics(string s)
    {
        var sb = new StringBuilder(s.Length);
        foreach (var c in s)
        {
            if (!Diacritics.Contains(c))
                sb.Append(c);
        }
        return sb.ToString();
    }

    private string ToIpaLegacyV1(string text)
    {
        text = Diacritize(NormalizeLikeTrainingData(EnglishToArabicLetters(text)));

        var output = new StringBuilder();
        var word = new StringBuilder();
        foreach (var ch in text + " ")
        {
            if (Punctuation.ContainsKey(ch) || char.IsWhiteSpace(ch))
            {
                if (word.Length > 0) { output.Append(WordToIpaLegacyV1(word.ToString())); word.Clear(); }
                output.Append(Punctuation.GetValueOrDefault(ch, " "));
            }
            else
            {
                word.Append(ch);
            }
        }

        var s = string.Join(' ', output.ToString().Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
        foreach (var p in ",.?!")
            s = s.Replace(" " + p, p.ToString());
        return s;
    }

    // ---------- English words -> Arabic letters (the voice never heard Latin letters while training) ----------

    private static readonly Dictionary<string, string> EnglishWords = new(StringComparer.OrdinalIgnoreCase)
    {
        ["ok"] = "اوكيه", ["okay"] = "اوكيه", ["hi"] = "هاي", ["hello"] = "هالو", ["yes"] = "يس", ["no"] = "نو",
        ["sorry"] = "سوري", ["thanks"] = "ثانكس", ["please"] = "بليز", ["email"] = "ايميل", ["mail"] = "ميل",
        ["online"] = "اونلاين", ["offline"] = "اوفلاين", ["data"] = "داتا", ["database"] = "داتا بيز",
        ["server"] = "سيرفر", ["report"] = "ريبورت", ["excel"] = "اكسيل", ["word"] = "وورد", ["sql"] = "اس كيو ال",
        ["app"] = "اب", ["windows"] = "ويندوز", ["office"] = "اوفيس", ["google"] = "جوجل", ["microsoft"] = "مايكروسوفت",
        ["mobile"] = "موبايل", ["tablet"] = "تابلت", ["laptop"] = "لابتوب", ["internet"] = "انترنت", ["wifi"] = "واي فاي",
        ["password"] = "باسوورد", ["user"] = "يوزر", ["admin"] = "ادمن", ["system"] = "سيستم", ["order"] = "اوردر",
        ["invoice"] = "انفويس", ["account"] = "اكاونت", ["login"] = "لوجين", ["file"] = "فايل", ["code"] = "كود",
        ["phone"] = "فون", ["iphone"] = "اي فون", ["android"] = "اندرويد", ["samsung"] = "سامسونج", ["apple"] = "ابل",
        ["dell"] = "ديل", ["lenovo"] = "لينوفو", ["hp"] = "اتش بي", ["router"] = "راوتر", ["switch"] = "سويتش",
        ["printer"] = "برنتر", ["scanner"] = "سكانر", ["camera"] = "كاميرا", ["keyboard"] = "كيبورد", ["mouse"] = "ماوس",
        ["computer"] = "كمبيوتر", ["version"] = "نسخة", ["copy"] = "نسخة", ["pro"] = "برو", ["plus"] = "بلس", ["max"] = "ماكس",
        ["pepsi"] = "بيبسي", ["coca"] = "كوكا", ["cola"] = "كولا", ["sprite"] = "سبرايت", ["fanta"] = "فانتا",
        ["cash"] = "كاش", ["visa"] = "فيزا", ["shift"] = "شيفت", ["target"] = "تارجت", ["branch"] = "برانش",
        ["discount"] = "ديسكاونت", ["stock"] = "ستوك", ["pos"] = "بي او اس", ["erp"] = "اي ار بي", ["hr"] = "اتش ار",
    };

    private static readonly Dictionary<char, string> LetterNames = new()
    {
        ['a'] = "ايه", ['b'] = "بي", ['c'] = "سي", ['d'] = "دي", ['e'] = "اي", ['f'] = "اف", ['g'] = "جي", ['h'] = "اتش",
        ['i'] = "اي", ['j'] = "جيه", ['k'] = "كيه", ['l'] = "ال", ['m'] = "ام", ['n'] = "ان", ['o'] = "او", ['p'] = "بي",
        ['q'] = "كيو", ['r'] = "ار", ['s'] = "اس", ['t'] = "تي", ['u'] = "يو", ['v'] = "في", ['w'] = "دبليو", ['x'] = "اكس",
        ['y'] = "واي", ['z'] = "زد",
    };

    private static readonly (string En, string Ar)[] EnglishSpellings =
    [
        ("tion", "شن"), ("sion", "شن"), ("ture", "تشر"), ("sh", "ش"), ("ch", "تش"), ("th", "ث"), ("ph", "ف"), ("ck", "ك"),
        ("gh", ""), ("qu", "كو"), ("oo", "و"), ("ee", "ي"), ("ea", "ي"), ("ie", "ي"), ("ou", "او"), ("ow", "او"),
        ("oa", "و"), ("ai", "ي"), ("ay", "اي"), ("ey", "اي"), ("x", "كس"),
    ];

    /// <summary>"SQL" -> "اس كيو ال", "Excel" -> "اكسيل", "Dell" -> "ديل" (Egyptian reading of English words).</summary>
    public static string EnglishToArabicLetters(string text) =>
        System.Text.RegularExpressions.Regex.Replace(text, "[A-Za-z]+", m =>
        {
            var w = m.Value;
            if (EnglishWords.TryGetValue(w, out var known)) return known;
            if (w.Length == 1 || (w.Length <= 5 && w.All(char.IsUpper)) || !w.Any(c => "aeiouyAEIOUY".Contains(c)))
                return string.Join(" ", w.ToLowerInvariant().Select(c => LetterNames[c]));   // acronyms: PDF, SMS, HR
            return SpellEnglishWord(w.ToLowerInvariant());
        });

    private static string SpellEnglishWord(string w)
    {
        var sb = new StringBuilder();
        for (int i = 0; i < w.Length;)
        {
            if (i > 0 && w[i] == w[i - 1] && !"aeiou".Contains(w[i])) { i++; continue; }        // ll, ss, tt -> one letter
            var rule = EnglishSpellings.FirstOrDefault(r => string.CompareOrdinal(w, i, r.En, 0, r.En.Length) == 0);
            if (rule.En != null)
            {
                sb.Append(i == 0 && "aeiou".Contains(w[0]) && !rule.Ar.StartsWith('ا') ? "ا" + rule.Ar : rule.Ar);
                i += rule.En.Length;
                continue;
            }
            char c = w[i], next = i + 1 < w.Length ? w[i + 1] : '\0';
            bool first = i == 0, last = i == w.Length - 1;
            sb.Append(c switch
            {
                'a' => "ا",
                'e' => last && w.Length > 3 ? "" : first ? "ا" : "ي",
                'i' => first ? "ا" : "ي",
                'o' => first ? "او" : "و",
                'u' => "ا",
                'y' => "ي",
                'c' => "eiy".Contains(next) ? "س" : "ك",
                'b' => "ب", 'd' => "د", 'f' => "ف", 'g' => "ج", 'h' => "ه", 'j' => "ج", 'k' => "ك", 'l' => "ل", 'm' => "م",
                'n' => "ن", 'p' => "ب", 'q' => "ك", 'r' => "ر", 's' => "س", 't' => "ت", 'v' => "ف", 'w' => "و", 'z' => "ز",
                _ => "",
            });
            i++;
        }
        return sb.ToString();
    }

    /// <summary>Adds fatha/kasra/damma/shadda/sukun after every Arabic letter (existing diacritics are replaced).</summary>
    public string Diacritize(string text)
    {
        var source = text.Where(c => !Diacritics.Contains(c)).ToArray();
        var ids = source.Select(c => Digits.Contains(c) ? '#' : c).Where(_inputIds.ContainsKey).Select(c => _inputIds[c]).ToArray();
        if (ids.Length == 0)
            return text;

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("char_inputs", new DenseTensor<long>(ids, [1, ids.Length])),
            NamedOnnxValue.CreateFromTensor("diac_inputs", new DenseTensor<long>(Enumerable.Repeat(_noHint, ids.Length).ToArray(), [1, ids.Length])),
            NamedOnnxValue.CreateFromTensor("input_lengths", new DenseTensor<long>(new long[] { ids.Length }, [1])),
        };
        using var results = _session.Run(inputs);
        var predicted = results.First(r => r.Name == "predictions").AsEnumerable<byte>().ToArray();

        var sb = new StringBuilder();
        int k = 0;
        foreach (var c in source)
        {
            sb.Append(c);
            if (Digits.Contains(c) || _inputIds.ContainsKey(c))
            {
                if (k < predicted.Length) sb.Append(_targets.GetValueOrDefault(predicted[k], ""));
                k++;
            }
        }
        return sb.ToString();
    }

    private static string WordToIpaV2(string word)
    {
        var L = new List<(char Ch, List<char> D)>();
        foreach (var c in word)
        {
            if (Diacritics.Contains(c)) { if (L.Count > 0) L[^1].D.Add(c); }
            else L.Add((c, []));
        }
        if (L.Count == 0)
            return string.Empty;

        var o = new List<string>();
        string Last() => o.Count > 0 ? o[^1] : "\0";
        int i = 0, start = 0, articleEnd = -1;

        // Definite article "ال" (also after و ب ف ك): Egyptian "il", sun letters assimilate (الشمس -> iʃʃams, والفرع -> wilfarʕ)
        foreach (var n in new[] { 1, 2 })
        {
            if (L.Count > n + 2 && L.Take(n).All(x => "وبفك".Contains(x.Ch)) && L[n].Ch == 'ا' && L[n + 1].Ch == 'ل')
            {
                start = n;
                break;
            }
        }
        if (L.Count > start + 2 && "اٱ".Contains(L[start].Ch) && L[start + 1].Ch == 'ل')
        {
            for (int p = 0; p < start; p++)
            {
                o.Add(Consonants[L[p].Ch]);
                if (p == start - 1)
                {
                    o.Add("i"); // Egyptian: و+ال -> wil, ب+ال -> bil, ف+ال -> fil
                }
                else
                {
                    o.Add(L[p].Ch == 'و' ? "wi" : "a");
                }
            }
            if (start == 0) o.Add("i");
            if (!SunLetters.Contains(L[start + 2].Ch)) o.Add("l");
            i = articleEnd = start + 2;
        }
        else if (L.Count > 3 && L[0].Ch == 'ل' && L[1].Ch == 'ل')
        {
            o.Add("li");
            if (!SunLetters.Contains(L[2].Ch)) o.Add("l");
            i = 2;
        }

        int last = L.Count - 1;
        for (; i <= last; i++)
        {
            var (ch, d) = L[i];
            bool isLast = i == last;

            if (ch == 'آ')
            {
                o.Add("ʔ");
                o.Add("aː");
            }
            else if (ch == 'إ' && i == 0)
            {
                o.Add("ʔ");
                o.Add("i");
            }
            else if (ch == 'أ' && i == 0)
            {
                o.Add("ʔ");
                if (d.Contains('ُ')) o.Add("u");
                else if (d.Contains('ِ')) o.Add("i");
                else o.Add("a");
            }
            else if (ch is 'ا' or 'ى')
            {
                if (i == 0)
                {
                    // Initial Hamzat-Wasl before consonant cluster (اشتراك، احتياطية، استلام، انتظار) -> Egyptian "i"
                    bool isWaslCluster = ch == 'ا' && !d.Contains('َ') && !d.Contains('ُ') &&
                                         (d.Contains('ِ') || (L.Count >= 4 && (L[1].D.Count == 0 || L[1].D.Contains(Sukun))));
                    o.Add(isWaslCluster ? "i" : d.Contains('ُ') ? "u" : "a");
                }
                else if (i == articleEnd) o.Add("i");
                else if (isLast && L[i - 1].Ch == 'و') { }          // نزلوا: silent alif
                else if (Last() == "an") { }                        // شكرًا
                else if (Last() == "a") o.Add(isLast ? "" : "ː");
                else if (Last() is "i" or "u" && L[i - 1].Ch is not ('ي' or 'و'))
                {
                    // Fix wrong libtashkeel kasra/damma right before alif ("لِابْتُوب" -> "laː...", never impossible "liaː")
                    o[^1] = "a";
                    if (!isLast) o.Add("ː");
                }
                else o.Add(isLast ? "a" : "aː");
            }
            else if (ch == 'ة')
            {
                // Crucial Egyptian rule: تاء مربوطة at word end is ALWAYS "-a" (makana, fatuːra), mid-word "-it"
                if (isLast)
                {
                    if (Last() != "a" && Last() != "aː")
                        o.Add("a");
                }
                else
                {
                    if (Last() == "a") o[^1] = "i";
                    else if (Last() != "i") o.Add("i");
                    o.Add("t");
                }
            }
            else if (ch == 'ه' && isLast && L.Count >= 3)
            {
                // Egyptian 3rd-person masculine suffix "-ه" (سعره -> siʕru, مكانه -> makaːnu, رقمه -> raʔamu)
                var prev = Last();
                if (prev is "aː" or "iː" or "uː" or "eː" or "oː")
                {
                    // After long vowel (معاه, عليه): final h is silent in Egyptian
                }
                else
                {
                    if (prev is "a" or "i" or "u")
                        o[^1] = "u";
                    else
                        o.Add("u");
                }
            }
            else if (Consonants.TryGetValue(ch, out var c))
            {
                // Egyptian word-final nisba "-ي" (الأرضي، الرئيسي، الشهري): never Fusha "-ijj", always clean "-i"
                if (isLast && ch == 'ي' && Last() == "i")
                {
                    continue;
                }
                // Do NOT turn ي/و into long vowel if followed by ا/ى/ة (so "احتياطية", "صيانة", "زيارة" keep glide "j"/"w")
                bool followedByAlifOrTa = i + 1 <= last && L[i + 1].Ch is 'ا' or 'ى' or 'ة';
                if (!followedByAlifOrTa && ch is 'و' or 'ي' && o.Count > 0 &&
                    (d.Count == 0 || d.Contains(Sukun)) && !d.Contains(Shadda) && Last() == (ch == 'و' ? "u" : "i"))
                {
                    o.Add("ː");
                    continue;
                }
                o.Add(c);
                if (d.Contains(Shadda))
                {
                    o.Add(c);
                    // Sun-letter assimilation right after "ال": ensure vowel follows shadda
                    if (i == articleEnd && !d.Any(Vowels.ContainsKey) && !isLast)
                        o.Add("a");
                }
                if (d.Contains(TanweenFath) && (isLast || (i == last - 1 && L[last].Ch is 'ا' or 'ى')))
                {
                    o.Add("an");
                }
                else if (!isLast)
                {
                    bool addedVowel = false;
                    foreach (var x in d)
                    {
                        if (Vowels.TryGetValue(x, out var v)) { o.Add(v); addedVowel = true; break; }
                    }
                    // Prevent unpronounceable 3-consonant clusters at start of word (Egyptian epenthesis)
                    if (!addedVowel && i == 0 && ch == 'و')
                        o.Add("i"); // Egyptian "و" prefix -> "wi"
                }
            }
            else if (char.IsAscii(ch) && char.IsLetter(ch))
            {
                o.Add(char.ToLowerInvariant(ch).ToString());
            }
        }
        return PostProcessEgyptianWordIpa(string.Concat(o), L.Count);
    }

    private static bool IsIpaVowelChar(char c) => c is 'a' or 'e' or 'i' or 'o' or 'u';

    /// <summary>
    /// Applies universal Cairene Egyptian phonological laws to any non-lexicon word:
    ///   1. Dual "-atajn" / "-ajn" -> "-iteːn" / "-eːn" (نسختين -> nusxiteːn, يومين -> joːmeːn).
    ///   2. Closed-syllable vowel shortening: Vː + C₁C₂ -> V + C₁C₂ (saːmsuːnɡ -> samsunɡ, ʃiːbsi -> ʃibsi).
    ///   3. Epenthetic 'i' inside 3-consonant clusters: C₁C₂C₃ -> C₁iC₂C₃ (birntur -> birintur) so VITS never chokes.
    /// </summary>
    private static string PostProcessEgyptianWordIpa(string rawIpa, int arabicLetterCount)
    {
        if (rawIpa.Length < 3)
            return rawIpa;

        // 1. Egyptian dual endings ("-تَيْن" -> "-iteːn", "-َيْن" -> "-eːn")
        if (rawIpa.EndsWith("atajn", StringComparison.Ordinal))
            rawIpa = rawIpa[..^5] + "iteːn";
        else if (arabicLetterCount >= 4 && rawIpa.EndsWith("ajn", StringComparison.Ordinal))
            rawIpa = rawIpa[..^3] + "eːn";

        // Tokenize IPA into atomic phonemes (keeping pharyngealized 'sˤ', 'tˤ', 'dˤ', 'zˤ' and long vowels 'aː'..'uː' intact)
        var units = new List<string>(rawIpa.Length);
        for (int idx = 0; idx < rawIpa.Length; idx++)
        {
            var u = rawIpa[idx].ToString();
            while (idx + 1 < rawIpa.Length && rawIpa[idx + 1] is 'ˤ' or 'ː')
            {
                u += rawIpa[idx + 1];
                idx++;
            }
            units.Add(u);
        }

        static bool IsConsonant(string u) => u.Length > 0 && !IsIpaVowelChar(u[0]);

        // 2. Closed-syllable shortening: Vː before two consonants (not geminate at end) -> short V
        for (int idx = 0; idx + 2 < units.Count; idx++)
        {
            if (units[idx].EndsWith('ː') && IsIpaVowelChar(units[idx][0]) &&
                IsConsonant(units[idx + 1]) && IsConsonant(units[idx + 2]))
            {
                units[idx] = units[idx][0].ToString();
            }
        }

        // 3. Epenthesis for 3-consonant clusters (C₁C₂C₃ -> C₁C₂iC₃, or C₁iC₂C₃ when C₁ == C₂)
        var cleaned = new List<string>(units.Count + 2);
        for (int idx = 0; idx < units.Count; idx++)
        {
            cleaned.Add(units[idx]);
            if (idx + 2 < units.Count &&
                IsConsonant(units[idx]) && IsConsonant(units[idx + 1]) && IsConsonant(units[idx + 2]))
            {
                // Don't split a geminate consonant (shadda: tt, ss, mm); insert epenthetic 'i' right after the geminate instead!
                if (units[idx] != units[idx + 1])
                {
                    cleaned.Add("i");
                }
            }
        }

        return string.Concat(cleaned);
    }

    private static string WordToIpaLegacyV1(string word)
    {
        var L = new List<(char Ch, List<char> D)>();
        foreach (var c in word)
        {
            if (Diacritics.Contains(c)) { if (L.Count > 0) L[^1].D.Add(c); }
            else L.Add((c, []));
        }

        var o = new List<string>();
        string Last() => o.Count > 0 ? o[^1] : "\0";
        int i = 0, start = 0, articleEnd = -1;

        foreach (var n in new[] { 1, 2 })
        {
            if (L.Count > n + 2 && L.Take(n).All(x => "وبفك".Contains(x.Ch)) && L[n].Ch == 'ا' && L[n + 1].Ch == 'ل')
            {
                start = n;
                break;
            }
        }
        if (L.Count > start + 2 && "اٱ".Contains(L[start].Ch) && L[start + 1].Ch == 'ل')
        {
            for (int p = 0; p < start; p++)
            {
                o.Add(Consonants[L[p].Ch]);
                o.Add(p == start - 1 ? "i" : "a");
            }
            if (start == 0) o.Add("i");
            if (!SunLetters.Contains(L[start + 2].Ch)) o.Add("l");
            i = articleEnd = start + 2;
        }
        else if (L.Count > 3 && L[0].Ch == 'ل' && L[1].Ch == 'ل' && SunLetters.Contains(L[2].Ch) && L[2].D.Contains(Shadda))
        {
            o.Add("li");
            i = 2;
        }

        int last = L.Count - 1;
        for (; i <= last; i++)
        {
            var (ch, d) = L[i];
            bool isLast = i == last;

            if (ch is 'ا' or 'ى')
            {
                if (i == 0) o.Add("a");
                else if (i == articleEnd) o.Add("i");
                else if (isLast && L[i - 1].Ch == 'و') { }
                else if (Last() == "an") { }
                else if (Last() == "a") o.Add(isLast ? "" : "ː");
                else o.Add(isLast ? "a" : "aː");
            }
            else if (ch == 'آ')
            {
                o.Add("ʔaː");
            }
            else if (ch == 'ة')
            {
                if (Last() != "a") o.Add("a");
            }
            else if (Consonants.TryGetValue(ch, out var c))
            {
                if (ch is 'و' or 'ي' && o.Count > 0 && (d.Count == 0 || d.Contains(Sukun)) && Last() == (ch == 'و' ? "u" : "i"))
                {
                    o.Add("ː");
                    continue;
                }
                o.Add(c);
                if (d.Contains(Shadda)) o.Add(c);
                if (d.Contains(TanweenFath) && (isLast || (i == last - 1 && L[last].Ch is 'ا' or 'ى')))
                    o.Add("an");
                else if (!isLast)
                {
                    foreach (var x in d)
                        if (Vowels.TryGetValue(x, out var v)) { o.Add(v); break; }
                }
            }
            else if (char.IsAscii(ch) && char.IsLetter(ch))
            {
                o.Add(char.ToLowerInvariant(ch).ToString());
            }
        }
        return string.Concat(o);
    }

    public void Dispose() => _session.Dispose();
}
