//! Windows-integrated autocorrect & predictive word suggestions above the text cursor.
//!
//! Combines:
//! 1. Windows built-in COM `ISpellChecker` (`ole32.dll`, background STA worker, zero UI block)
//!    for OS-dictionary spelling checks, AutoCorrect replacements, and user custom words.
//! 2. Instant frame-0 CPU prefix prediction from active conversation vocabulary + a frequency-
//!    ranked English lexicon + common typo table.
//! Renders a compact 3-suggestion floating pill strip directly above the `TextEdit` caret.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use eframe::egui::{self, CornerRadius, Frame, Key, Margin, RichText, Stroke};
use parking_lot::Mutex;

const MAX_SUGGESTIONS: usize = 3;
const MAX_SPELL_CACHE: usize = 2048;
const MAX_CONTEXT_WORDS: usize = 1600;

/// Frequency-ordered common English + technical studio vocabulary for instant frame-0 prefix suggestions.
const COMMON_WORDS_STR: &str = "\
the be to of and a in that have I it for not on with he as you do at this but his by from they we say her she or an will my one all would there their what so up out if about who get which go me when make can like time no just him know take people into year your good some could them see other than then now look only come its over think also back after use two how our work first well way even new want because any these give day most us \
is are was were been being am has had did does doing having made said went got came took saw knew thought told became left felt put brought began kept held wrote stood heard let meant set met ran paid sat spoke lay led read grew lost fell sent built understood drew broke spent cut rose drove bought wore chose \
very much more many such here where why how what when which while though although however therefore meanwhile instead besides otherwise anyway still already yet soon later today tonight tomorrow yesterday always never often sometimes usually rarely actually basically certainly clearly definitely especially exactly finally generally honestly immediately likely maybe naturally obviously particularly possibly probably quickly really recently simply suddenly truly usually \
able about above across actually add after again against almost alone along already also although always among amount another answer any anyone anything anywhere appear apply approach area argue around arrive article ask assume attack attention audience author available avoid away \
back bad bag ball bank base basic beat beautiful became because become bed before begin behavior behind believe benefit best better between beyond big bill billion bit black blood blue board body book born both box boy break bring brother budget build building business buy \
call camera campaign can cancer candidate capital car card care career carry case catch cause cell center central century certain certainly chair challenge chance change character charge check child choice choose church citizen city civil claim class clear clearly close coach cold collection college color come commercial common community company compare computer concern condition conference congress consider consumer contain continue control cost could country couple course court cover create crime cultural culture cup current customer cut \
dark data daughter day dead deal death debate decade decide decision deep defense degree democrat democratic describe design despite detail determine develop development die difference different difficult dinner direction director discover discuss discussion disease doctor dog door down draw dream drive drop drug during \
each early east easy eat economic economy edge education effect effort eight either election else employee end energy enjoy enough enter entire environment environmental especially establish even evening event ever every everybody everyone everything evidence exactly example executive exist expect experience expert explain eye \
face fact factor fail fall family far fast father fear federal feel feeling few field fight figure fill film final finally financial find fine finger finish fire firm first fish five floor fly focus follow food foot for force foreign forget form former forward four free friend from front full fund future \
game garden gas general generation get girl give glass go goal good government great green ground group grow growth guess gun guy \
hair half hand hang happen happy hard have he head health hear heart heat heavy help her here herself high him himself his history hit hold home hope hospital hot hotel hour house how however huge human hundred husband \
idea identify image imagine impact important improve include including increase indeed indicate individual industry information inside instead institution interest interesting international interview into investment involve issue it item its itself \
job join just keep key kid kill kind kitchen know knowledge land language large last late later laugh law lawyer lay lead leader learn least leave left leg legal less let letter level lie life light like likely line list listen little live local long look lose loss lot love low \
machine magazine main maintain major majority make man manage management manager many market marriage material matter may maybe me mean measure media medical meet meeting member memory mention message method middle might military million mind minute miss mission model modern moment money month more morning most mother mouth move movement movie Mr Mrs much music must my myself \
name nation national natural nature near nearly necessary need network never new news newspaper next nice night no none nor north not note nothing notice now number \
occur off offer office officer official often oil ok old on once one only onto open operation opportunity option or order organization other others our out outside over own owner \
page pain painting paper parent part participant particular particularly party pass past patient pattern pay peace people per perform performance perhaps period person personal phone physical pick picture piece place plan plant play player point police policy political politics poor popular population position positive possible power practice prepare present president pressure pretty prevent price private probably problem process produce product production professional professor program project property protect prove provide public pull purpose push put \
quality question quickly quite race radio raise range rate rather reach read ready real reality realize really reason receive recent recently recognize record red reduce reflect region relate relationship religious remain remember remove report represent republican require research resource respond response responsibility rest result return reveal rich right rise risk road rock role room rule run \
safe same save say scene school science scientist score sea season seat second section security see seek seem sell send senior sense series serious serve service set seven several shake share she shoot short shot should shoulder show side sign significant similar simple simply since sing single sister sit site situation six size skill skin small smile so social society soldier some somebody someone something sometimes son song soon sort sound source south southern space speak special specific speech spend sport spring staff stage stand standard star start state statement station stay step still stock stop store story strategy street strong structure student study stuff style subject success successful such suddenly suffer suggest summer support sure surface system \
table take talk task tax teach teacher team technology television tell ten tend term test than thank that the their them themselves then theory there these they thing think third this those though thought thousand threat three through throughout throw thus time to today together tonight too top total touch toward town trade traditional training travel treat tree trial trip trouble true truth try turn TV two type \
under understand unit until up upon us use usually value various very victim view violence visit voice vote \
wait walk wall want war watch water way we weapon wear week weight well west western what whatever when where whether which while white who whole whom whose why wide wife will win wind window wish with within without woman wonder word work worker world worry would write writer wrong yard yeah year yes yet you young your yourself \
hello thanks please sorry welcome alright okay cool awesome great sounds regenerate rewrite prompt message context memory assistant model server streaming cancel stopped loading download search settings history folder file desktop windows python code rust json markdown think thinking summarize summary continue branch delete edit copy paste select scroll keyboard cursor suggestion autocorrect prediction";

static COMMON_WORDS_ONCE: OnceLock<Vec<&'static str>> = OnceLock::new();

fn common_words() -> &'static [&'static str] {
    COMMON_WORDS_ONCE
        .get_or_init(|| {
            let mut seen = HashSet::new();
            let mut list = Vec::new();
            for w in COMMON_WORDS_STR.split_whitespace() {
                let lower = w.to_ascii_lowercase();
                if seen.insert(lower) {
                    list.push(w);
                }
            }
            list
        })
        .as_slice()
}

fn typo_replacement(lower: &str) -> Option<&'static str> {
    match lower {
        "teh" | "hte" => Some("the"),
        "adn" | "nad" => Some("and"),
        "taht" | "thta" => Some("that"),
        "waht" | "whta" => Some("what"),
        "wiht" | "whit" => Some("with"),
        "thier" => Some("their"),
        "recieve" => Some("receive"),
        "recieved" => Some("received"),
        "seperate" => Some("separate"),
        "definately" | "definitly" => Some("definitely"),
        "becuase" | "beacuse" | "becasue" => Some("because"),
        "untill" => Some("until"),
        "wierd" => Some("weird"),
        "wich" | "whcih" => Some("which"),
        "occured" => Some("occurred"),
        "tommorow" | "tommorrow" => Some("tomorrow"),
        "dont" => Some("don't"),
        "cant" => Some("can't"),
        "wont" => Some("won't"),
        "didnt" => Some("didn't"),
        "doesnt" => Some("doesn't"),
        "isnt" => Some("isn't"),
        "arent" => Some("aren't"),
        "wasnt" => Some("wasn't"),
        "werent" => Some("weren't"),
        "couldnt" => Some("couldn't"),
        "wouldnt" => Some("wouldn't"),
        "shouldnt" => Some("shouldn't"),
        "havent" => Some("haven't"),
        "hasnt" => Some("hasn't"),
        "hadnt" => Some("hadn't"),
        "youre" => Some("you're"),
        "theyre" => Some("they're"),
        "ive" => Some("I've"),
        "youve" => Some("you've"),
        "theyll" => Some("they'll"),
        "youll" => Some("you'll"),
        "im" => Some("I'm"),
        "thats" => Some("that's"),
        "whats" => Some("what's"),
        "theres" => Some("there's"),
        "heres" => Some("here's"),
        "alright" => Some("alright"),
        "alot" => Some("a lot"),
        "realy" => Some("really"),
        "prolly" => Some("probably"),
        "msg" => Some("message"),
        "regen" => Some("regenerate"),
        _ => None,
    }
}

#[derive(Default)]
struct ContextVocab {
    order: VecDeque<String>,
    set: HashSet<String>,
    last_feed_sig: u64,
}

static CONTEXT_VOCAB: OnceLock<Mutex<ContextVocab>> = OnceLock::new();

fn context_vocab() -> &'static Mutex<ContextVocab> {
    CONTEXT_VOCAB.get_or_init(|| Mutex::new(ContextVocab::default()))
}

/// Feeds recent conversation text into the dynamic suggestion vocabulary so words used
/// in the current chat or persona session appear at the top of prefix completions.
pub fn feed_context_text(signature: u64, text: &str) {
    let mut guard = context_vocab().lock();
    if guard.last_feed_sig == signature && signature != 0 {
        return;
    }
    guard.last_feed_sig = signature;
    for raw in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '\'' || c == '-')) {
        let w = raw.trim_matches(|c: char| c == '\'' || c == '-');
        if w.len() < 3 || w.len() > 36 || !w.chars().any(|c| c.is_ascii_alphabetic()) {
            continue;
        }
        let key = w.to_ascii_lowercase();
        if guard.set.contains(&key) {
            continue;
        }
        if guard.order.len() >= MAX_CONTEXT_WORDS
            && let Some(oldest) = guard.order.pop_front()
        {
            guard.set.remove(&oldest);
        }
        guard.set.insert(key);
        guard.order.push_back(w.to_string());
    }
}

#[derive(Debug, Clone, Default)]
struct SpellResult {
    misspelled: bool,
    autocorrect: Option<String>,
    suggestions: Vec<String>,
}

struct SpellCache {
    cache: HashMap<String, SpellResult>,
    order: VecDeque<String>,
    pending: HashSet<String>,
}

impl Default for SpellCache {
    fn default() -> Self {
        Self {
            cache: HashMap::new(),
            order: VecDeque::new(),
            pending: HashSet::new(),
        }
    }
}

struct WinSpellBridge {
    state: Arc<Mutex<SpellCache>>,
    tx: std::sync::mpsc::SyncSender<(String, Option<egui::Context>)>,
    unavailable: Arc<AtomicBool>,
}

static WIN_SPELL_BRIDGE: OnceLock<WinSpellBridge> = OnceLock::new();

fn win_spell_bridge() -> &'static WinSpellBridge {
    WIN_SPELL_BRIDGE.get_or_init(|| {
        let state = Arc::new(Mutex::new(SpellCache::default()));
        let unavailable = Arc::new(AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::sync_channel::<(String, Option<egui::Context>)>(128);
        let state_bg = Arc::clone(&state);
        let unavail_bg = Arc::clone(&unavailable);
        let _ = std::thread::Builder::new()
            .name("orchord-spellchecker".to_string())
            .spawn(move || {
                #[cfg(windows)]
                {
                    let Ok(checker) = win32_spell::WinSpellChecker::new() else {
                        unavail_bg.store(true, Ordering::Release);
                        return;
                    };
                    while let Ok((word, ctx_opt)) = rx.recv() {
                        let res = checker.check_and_suggest(&word);
                        {
                            let mut g = state_bg.lock();
                            g.pending.remove(&word);
                            if !g.cache.contains_key(&word) {
                                if g.order.len() >= MAX_SPELL_CACHE
                                    && let Some(old) = g.order.pop_front()
                                {
                                    g.cache.remove(&old);
                                }
                                g.order.push_back(word.clone());
                            }
                            g.cache.insert(word, res);
                        }
                        if let Some(ctx) = ctx_opt {
                            ctx.request_repaint();
                        }
                    }
                }
                #[cfg(not(windows))]
                {
                    let _ = (state_bg, unavail_bg, rx);
                }
            });
        WinSpellBridge {
            state,
            tx,
            unavailable,
        }
    })
}

fn query_windows_spellchecker(ctx: Option<&egui::Context>, word: &str) -> Option<SpellResult> {
    #[cfg(not(windows))]
    {
        let _ = (ctx, word);
        return None;
    }
    #[cfg(windows)]
    {
        let bridge = win_spell_bridge();
        if bridge.unavailable.load(Ordering::Acquire) {
            return None;
        }
        let key = word.to_ascii_lowercase();
        let mut g = bridge.state.lock();
        if let Some(cached) = g.cache.get(&key) {
            return Some(cached.clone());
        }
        if !g.pending.contains(&key) {
            g.pending.insert(key.clone());
            let _ = bridge.tx.try_send((key, ctx.cloned()));
        }
        None
    }
}

#[cfg(windows)]
mod win32_spell {
    use super::SpellResult;
    use std::ffi::c_void;
    use std::ptr::null_mut;

    #[repr(C)]
    #[derive(Copy, Clone)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    const COINIT_APARTMENTTHREADED: u32 = 0x2;
    const CLSCTX_INPROC_SERVER: u32 = 0x1;
    const CORRECTIVE_ACTION_NONE: i32 = 0;
    const CORRECTIVE_ACTION_REPLACE: i32 = 2;

    const CLSID_SPELL_CHECKER_FACTORY: Guid = Guid {
        data1: 0x7AB3_6653,
        data2: 0x1796,
        data3: 0x484B,
        data4: [0xBD, 0xFA, 0xE7, 0x4F, 0x1D, 0xB7, 0xC1, 0xDC],
    };
    const IID_ISPELL_CHECKER_FACTORY: Guid = Guid {
        data1: 0x8E01_8A9D,
        data2: 0x2415,
        data3: 0x4677,
        data4: [0xBF, 0x08, 0x79, 0x4E, 0xA6, 0x1F, 0x94, 0xBB],
    };

    #[repr(C)]
    struct ComObject {
        vtbl: *const *const c_void,
    }

    struct ComPtr(*mut ComObject);

    impl ComPtr {
        unsafe fn method(&self, idx: usize) -> *const c_void {
            unsafe { *(*self.0).vtbl.add(idx) }
        }
    }

    impl Drop for ComPtr {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let release: unsafe extern "system" fn(*mut ComObject) -> u32 =
                        std::mem::transmute(self.method(2));
                    release(self.0);
                }
            }
        }
    }

    #[link(name = "ole32")]
    unsafe extern "system" {
        fn CoInitializeEx(pv_reserved: *mut c_void, dw_co_init: u32) -> i32;
        fn CoUninitialize();
        fn CoCreateInstance(
            rclsid: *const Guid,
            p_unk_outer: *mut c_void,
            dw_cls_context: u32,
            riid: *const Guid,
            ppv: *mut *mut c_void,
        ) -> i32;
        fn CoTaskMemFree(pv: *mut c_void);
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    unsafe fn take_com_str(ptr: *mut u16) -> String {
        if ptr.is_null() {
            return String::new();
        }
        let mut len = 0usize;
        while len < 256 && unsafe { *ptr.add(len) } != 0 {
            len += 1;
        }
        let out = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(ptr, len) });
        unsafe { CoTaskMemFree(ptr.cast()) };
        out
    }

    pub(super) struct WinSpellChecker {
        checker: ComPtr,
        com_initialized: bool,
    }

    impl WinSpellChecker {
        pub(super) fn new() -> Result<Self, ()> {
            unsafe {
                let hr_init = CoInitializeEx(null_mut(), COINIT_APARTMENTTHREADED);
                let com_initialized = hr_init >= 0;

                let mut factory_raw: *mut c_void = null_mut();
                let hr = CoCreateInstance(
                    &CLSID_SPELL_CHECKER_FACTORY,
                    null_mut(),
                    CLSCTX_INPROC_SERVER,
                    &IID_ISPELL_CHECKER_FACTORY,
                    &mut factory_raw,
                );
                if hr < 0 || factory_raw.is_null() {
                    if com_initialized {
                        CoUninitialize();
                    }
                    return Err(());
                }
                let factory = ComPtr(factory_raw.cast());

                let is_supported: unsafe extern "system" fn(*mut ComObject, *const u16, *mut i32) -> i32 =
                    std::mem::transmute(factory.method(4));
                let create_checker: unsafe extern "system" fn(
                    *mut ComObject,
                    *const u16,
                    *mut *mut c_void,
                ) -> i32 = std::mem::transmute(factory.method(5));

                let mut chosen_tag: Option<Vec<u16>> = None;
                for lang in ["en-US", "en-GB", "en"] {
                    let wide = to_wide(lang);
                    let mut supported: i32 = 0;
                    if is_supported(factory.0, wide.as_ptr(), &mut supported) >= 0 && supported != 0 {
                        chosen_tag = Some(wide);
                        break;
                    }
                }
                let tag = match chosen_tag {
                    Some(t) => t,
                    None => {
                        if com_initialized {
                            CoUninitialize();
                        }
                        return Err(());
                    }
                };

                let mut checker_raw: *mut c_void = null_mut();
                let hr2 = create_checker(factory.0, tag.as_ptr(), &mut checker_raw);
                if hr2 < 0 || checker_raw.is_null() {
                    if com_initialized {
                        CoUninitialize();
                    }
                    return Err(());
                }
                Ok(Self {
                    checker: ComPtr(checker_raw.cast()),
                    com_initialized,
                })
            }
        }

        pub(super) fn check_and_suggest(&self, word: &str) -> SpellResult {
            let mut out = SpellResult::default();
            let wide = to_wide(word);
            unsafe {
                // ISpellChecker::Check (slot 4)
                let check_fn: unsafe extern "system" fn(
                    *mut ComObject,
                    *const u16,
                    *mut *mut c_void,
                ) -> i32 = std::mem::transmute(self.checker.method(4));
                let mut enum_err_raw: *mut c_void = null_mut();
                if check_fn(self.checker.0, wide.as_ptr(), &mut enum_err_raw) >= 0
                    && !enum_err_raw.is_null()
                {
                    let enum_err = ComPtr(enum_err_raw.cast());
                    let next_err: unsafe extern "system" fn(
                        *mut ComObject,
                        *mut *mut c_void,
                    ) -> i32 = std::mem::transmute(enum_err.method(3));
                    let mut err_raw: *mut c_void = null_mut();
                    if next_err(enum_err.0, &mut err_raw) == 0 && !err_raw.is_null() {
                        let err_obj = ComPtr(err_raw.cast());
                        let get_action: unsafe extern "system" fn(
                            *mut ComObject,
                            *mut i32,
                        ) -> i32 = std::mem::transmute(err_obj.method(5));
                        let get_repl: unsafe extern "system" fn(
                            *mut ComObject,
                            *mut *mut u16,
                        ) -> i32 = std::mem::transmute(err_obj.method(6));
                        let mut action: i32 = 0;
                        if get_action(err_obj.0, &mut action) >= 0 && action != CORRECTIVE_ACTION_NONE
                        {
                            out.misspelled = true;
                            if action == CORRECTIVE_ACTION_REPLACE {
                                let mut repl_ptr: *mut u16 = null_mut();
                                if get_repl(err_obj.0, &mut repl_ptr) >= 0 {
                                    let repl = take_com_str(repl_ptr);
                                    if !repl.is_empty() {
                                        out.autocorrect = Some(repl);
                                    }
                                }
                            }
                        }
                    }
                }

                if out.misspelled {
                    // ISpellChecker::Suggest (slot 5)
                    let suggest_fn: unsafe extern "system" fn(
                        *mut ComObject,
                        *const u16,
                        *mut *mut c_void,
                    ) -> i32 = std::mem::transmute(self.checker.method(5));
                    let mut enum_str_raw: *mut c_void = null_mut();
                    if suggest_fn(self.checker.0, wide.as_ptr(), &mut enum_str_raw) >= 0
                        && !enum_str_raw.is_null()
                    {
                        let enum_str = ComPtr(enum_str_raw.cast());
                        let next_str: unsafe extern "system" fn(
                            *mut ComObject,
                            u32,
                            *mut *mut u16,
                            *mut u32,
                        ) -> i32 = std::mem::transmute(enum_str.method(3));
                        for _ in 0..6 {
                            let mut s_ptr: *mut u16 = null_mut();
                            let mut fetched: u32 = 0;
                            if next_str(enum_str.0, 1, &mut s_ptr, &mut fetched) != 0 || fetched == 0
                            {
                                break;
                            }
                            let s = take_com_str(s_ptr);
                            if !s.is_empty() && !out.suggestions.contains(&s) {
                                out.suggestions.push(s);
                            }
                        }
                    }
                }
            }
            out
        }
    }

    impl Drop for WinSpellChecker {
        fn drop(&mut self) {
            if self.com_initialized {
                unsafe { CoUninitialize() };
            }
        }
    }

    /// Synchronously checks spelling & suggestions in tests on Windows.
    #[cfg(test)]
    pub(super) fn sync_check_for_test(word: &str) -> Result<SpellResult, ()> {
        let checker = WinSpellChecker::new()?;
        Ok(checker.check_and_suggest(word))
    }
}

/// Extracts `(start_byte, end_byte, start_char, end_char, word)` around `cursor_char`.
/// Ignores slash commands (`/claude`), `@mentions`, URLs, and pure numbers.
pub fn word_under_cursor(text: &str, cursor_char: usize) -> Option<(usize, usize, usize, usize, String)> {
    let char_count = text.chars().count();
    let clamped_cursor = cursor_char.min(char_count);

    let mut char_to_byte: Vec<usize> = text.char_indices().map(|(b, _)| b).collect();
    char_to_byte.push(text.len());
    let chars: Vec<char> = text.chars().collect();

    let is_word_ch = |ch: char| ch.is_ascii_alphabetic() || ch == '\'';
    if clamped_cursor == 0 || !is_word_ch(chars[clamped_cursor - 1]) {
        // Also allow if cursor sits right before a word char and inside one, no — Windows
        // predicts on the word just before/around the cursor when touching word chars.
        if clamped_cursor >= chars.len() || !is_word_ch(chars[clamped_cursor]) {
            return None;
        }
    }

    let mut start_c = clamped_cursor;
    while start_c > 0 && is_word_ch(chars[start_c - 1]) {
        start_c -= 1;
    }
    let mut end_c = clamped_cursor;
    while end_c < chars.len() && is_word_ch(chars[end_c]) {
        end_c += 1;
    }

    // Reject slash commands (`/claude`), paths, URLs, emails, and mentions
    if start_c > 0 && matches!(chars[start_c - 1], '/' | '\\' | '@' | ':' | '.' | '_' | '#') {
        return None;
    }

    let word: String = chars[start_c..end_c].iter().collect();
    let alpha_len = word.chars().filter(|c| c.is_ascii_alphabetic()).count();
    if alpha_len < 2 || word.len() > 36 {
        return None;
    }

    Some((
        char_to_byte[start_c],
        char_to_byte[end_c],
        start_c,
        end_c,
        word,
    ))
}

fn apply_case(typed: &str, suggestion: &str) -> String {
    if suggestion.contains('\'') && suggestion.starts_with("I'") {
        return suggestion.to_string();
    }
    let alphas: Vec<char> = typed.chars().filter(|c| c.is_ascii_alphabetic()).collect();
    if alphas.len() >= 2 && alphas.iter().all(|c| c.is_ascii_uppercase()) {
        return suggestion.to_ascii_uppercase();
    }
    if alphas.first().is_some_and(|c| c.is_ascii_uppercase()) {
        let mut chs = suggestion.chars();
        if let Some(first) = chs.next() {
            return format!("{}{}", first.to_ascii_uppercase(), chs.as_str());
        }
    }
    suggestion.to_string()
}

/// Computes up to 3 word suggestions (Windows autocorrect + spelling + prefix completions).
pub fn suggestions_for_word(ctx: Option<&egui::Context>, word: &str) -> Vec<String> {
    let lower = word.to_ascii_lowercase();
    if lower.chars().filter(|c| c.is_ascii_alphabetic()).count() < 2 {
        return Vec::new();
    }

    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let push_candidate = |cand: &str, out: &mut Vec<String>, seen: &mut HashSet<String>| {
        if out.len() >= MAX_SUGGESTIONS {
            return;
        }
        let shaped = apply_case(word, cand);
        if shaped == word {
            return;
        }
        let k = shaped.to_ascii_lowercase();
        if seen.insert(k) {
            out.push(shaped);
        }
    };

    // 1. Instant built-in typo / contraction fixes (0 ms, frame-0)
    if let Some(fix) = typo_replacement(&lower) {
        push_candidate(fix, &mut out, &mut seen);
    }

    // 2. Windows OS COM ISpellChecker (non-blocking background cache)
    let win_spell = query_windows_spellchecker(ctx, word);
    if let Some(ref sp) = win_spell {
        if let Some(ref auto) = sp.autocorrect {
            push_candidate(auto, &mut out, &mut seen);
        }
        for s in &sp.suggestions {
            push_candidate(s, &mut out, &mut seen);
        }
    }

    // 3. Active conversation / context vocabulary prefix matches (most recent first)
    if out.len() < MAX_SUGGESTIONS {
        let guard = context_vocab().lock();
        for cw in guard.order.iter().rev() {
            let cl = cw.to_ascii_lowercase();
            if cl.starts_with(&lower) && cl.len() > lower.len() {
                push_candidate(cw, &mut out, &mut seen);
                if out.len() >= MAX_SUGGESTIONS {
                    break;
                }
            }
        }
    }

    // 4. Frequency-ranked English lexicon prefix matches
    if out.len() < MAX_SUGGESTIONS {
        for &w in common_words() {
            let wl = w.to_ascii_lowercase();
            if wl.starts_with(&lower) && wl.len() > lower.len() {
                push_candidate(w, &mut out, &mut seen);
                if out.len() >= MAX_SUGGESTIONS {
                    break;
                }
            }
        }
    }

    out
}

#[derive(Clone, Default)]
struct CursorSuggestUiState {
    open: bool,
    last_word: String,
    dismissed_word: Option<String>,
    suggestions: Vec<String>,
    word_start_byte: usize,
    word_end_byte: usize,
    word_start_char: usize,
}

fn replace_word_in_text(
    ctx: &egui::Context,
    id: egui::Id,
    text: &mut String,
    start_byte: usize,
    end_byte: usize,
    start_char: usize,
    suggestion: &str,
) {
    if start_byte > end_byte || end_byte > text.len() {
        return;
    }
    if !text.is_char_boundary(start_byte) || !text.is_char_boundary(end_byte) {
        return;
    }
    let after = &text[end_byte..];
    let add_space = after.is_empty()
        || !after
            .chars()
            .next()
            .is_some_and(|c| c.is_whitespace() || matches!(c, '.' | ',' | '!' | '?' | ':' | ';' | ')'));
    let inserted = if add_space {
        format!("{suggestion} ")
    } else {
        suggestion.to_string()
    };
    text.replace_range(start_byte..end_byte, &inserted);

    let new_cursor_char = start_char + inserted.chars().count();
    let mut tstate = egui::TextEdit::load_state(ctx, id).unwrap_or_default();
    tstate
        .cursor
        .set_char_range(Some(egui::text::CCursorRange::one(egui::text::CCursor::new(
            new_cursor_char,
        ))));
    tstate.store(ctx, id);
    ctx.memory_mut(|m| m.request_focus(id));
}

/// Renders an `egui::TextEdit` and, when enabled, displays a sleek Windows-style word
/// suggestion / autocorrect pill strip directly above the cursor (`Tab` or click inserts).
pub fn show_text_edit_with_suggestions(
    ui: &mut egui::Ui,
    text: &mut String,
    build_edit: impl for<'a> FnOnce(&'a mut String) -> egui::TextEdit<'a>,
    id: egui::Id,
    enabled: bool,
) -> egui::text_edit::TextEditOutput {
    if !enabled {
        return build_edit(text).id(id).show(ui);
    }

    let state_id = id.with("cursor_suggest_state");
    let popup_id = id.with("cursor_suggest_popup");
    let popup_layer = egui::LayerId::new(egui::Order::Foreground, popup_id);

    let mut ui_state: CursorSuggestUiState = ui
        .ctx()
        .data_mut(|d| d.get_temp::<CursorSuggestUiState>(state_id).unwrap_or_default());

    let mut tab_accepted = false;
    let mut esc_dismissed = false;
    if ui_state.open && !ui_state.suggestions.is_empty() {
        ui.ctx().input_mut(|i| {
            if i.consume_key(egui::Modifiers::NONE, Key::Tab) {
                tab_accepted = true;
            }
            if i.consume_key(egui::Modifiers::NONE, Key::Escape) {
                esc_dismissed = true;
            }
        });
    }

    if tab_accepted && let Some(first) = ui_state.suggestions.first().cloned() {
        replace_word_in_text(
            ui.ctx(),
            id,
            text,
            ui_state.word_start_byte,
            ui_state.word_end_byte,
            ui_state.word_start_char,
            &first,
        );
        ui_state.open = false;
        ui_state.suggestions.clear();
        ui_state.dismissed_word = None;
    }

    let text_edit = build_edit(text);
    let mut eff_filter = text_edit.get_event_filter();
    eff_filter.tab = eff_filter.tab || ui_state.open;
    eff_filter.escape = eff_filter.escape || ui_state.open;
    let text_edit = text_edit.id(id).event_filter(eff_filter);

    // Prevent clicking the floating suggestion pills above the cursor from blurring the TextEdit
    let pointer_on_popup = ui_state.open
        && ui
            .ctx()
            .pointer_interact_pos()
            .and_then(|pos| ui.ctx().layer_id_at(pos))
            == Some(popup_layer);
    let prev_surrender = ui
        .ctx()
        .options(|o| o.input_options.surrender_focus_on);
    if pointer_on_popup {
        ui.ctx().options_mut(|o| {
            o.input_options.surrender_focus_on = egui::SurrenderFocusOn::Never;
        });
    }

    let mut output = text_edit.show(ui);

    ui.ctx().options_mut(|o| {
        o.input_options.surrender_focus_on = prev_surrender;
    });

    if tab_accepted {
        output.response.mark_changed();
    }

    let has_focus = output.response.has_focus();
    let has_selection = output
        .cursor_range
        .as_ref()
        .is_some_and(|cr| cr.primary.index != cr.secondary.index);
    let cursor_char: usize = output
        .cursor_range
        .as_ref()
        .map(|cr| usize::from(cr.primary.index))
        .unwrap_or_else(|| text.chars().count());

    let word_info = if has_focus && !has_selection && !tab_accepted {
        word_under_cursor(text, cursor_char)
    } else {
        None
    };

    if output.response.gained_focus()
        || word_info
            .as_ref()
            .map(|w| w.4.as_str())
            != ui_state.dismissed_word.as_deref()
    {
        if !esc_dismissed {
            ui_state.dismissed_word = None;
        }
    }
    if esc_dismissed && let Some((_, _, _, _, ref w)) = word_info {
        ui_state.dismissed_word = Some(w.clone());
    }

    let suggestions = if let Some((sb, eb, sc, _ec, ref word)) = word_info
        && ui_state.dismissed_word.as_deref() != Some(word.as_str())
    {
        ui_state.word_start_byte = sb;
        ui_state.word_end_byte = eb;
        ui_state.word_start_char = sc;
        ui_state.last_word = word.clone();
        suggestions_for_word(Some(ui.ctx()), word)
    } else {
        Vec::new()
    };

    let show_bar = has_focus && !suggestions.is_empty() && !tab_accepted;
    ui_state.open = show_bar;
    ui_state.suggestions = suggestions.clone();

    if show_bar && let Some(cr) = output.cursor_range {
        let local_caret = output.galley.pos_from_cursor(cr.primary);
        let mut caret_rect = local_caret.translate(output.galley_pos.to_vec2());
        caret_rect.min.y = caret_rect
            .min
            .y
            .clamp(output.text_clip_rect.min.y, output.text_clip_rect.max.y);
        caret_rect.max.y = caret_rect
            .max
            .y
            .clamp(output.text_clip_rect.min.y, output.text_clip_rect.max.y);

        let screen = ui.ctx().viewport_rect();
        let est_w = (suggestions
            .iter()
            .map(|s| s.len() as f32 * 7.8 + 20.0)
            .sum::<f32>()
            + 26.0)
            .clamp(120.0, 360.0);
        let bar_h = 30.0;
        let x = caret_rect
            .min
            .x
            .clamp(screen.min.x + 8.0, (screen.max.x - est_w - 8.0).max(8.0));
        let above_y = caret_rect.min.y - bar_h - 6.0;
        let y = if above_y >= screen.min.y + 8.0 {
            above_y
        } else {
            (caret_rect.max.y + 6.0).min((screen.max.y - bar_h - 8.0).max(8.0))
        };

        let p = crate::theme::p();
        let mut clicked_idx: Option<usize> = None;
        egui::Area::new(popup_id)
            .order(egui::Order::Foreground)
            .fixed_pos(egui::pos2(x, y))
            .interactable(true)
            .show(ui.ctx(), |ui| {
                Frame::new()
                    .fill(p.bg_panel)
                    .stroke(Stroke::new(1.0, p.border_strong))
                    .corner_radius(CornerRadius::same(7))
                    .shadow(egui::epaint::Shadow {
                        offset: [0, 3],
                        blur: 10,
                        spread: 0,
                        color: p.shadow_popup,
                    })
                    .inner_margin(Margin::symmetric(6, 4))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            for (idx, word) in suggestions.iter().enumerate() {
                                let is_primary = idx == 0;
                                let btn = egui::Button::new(
                                    RichText::new(word)
                                        .size(12.0)
                                        .strong()
                                        .color(if is_primary {
                                            p.accent_blue_pill_fg
                                        } else {
                                            p.text_primary
                                        }),
                                )
                                .fill(if is_primary {
                                    p.accent_blue_pill_bg
                                } else {
                                    p.bg_input
                                })
                                .stroke(Stroke::new(
                                    1.0,
                                    if is_primary {
                                        p.accent_blue_border
                                    } else {
                                        p.border
                                    },
                                ))
                                .corner_radius(5.0)
                                .min_size(egui::vec2(0.0, 22.0));
                                let resp = ui
                                    .add(btn)
                                    .on_hover_text(if is_primary {
                                        "Click or press Tab to insert suggestion"
                                    } else {
                                        "Click to insert suggestion"
                                    });
                                if resp.clicked() {
                                    clicked_idx = Some(idx);
                                }
                            }
                            ui.label(
                                RichText::new("Tab")
                                    .size(10.0)
                                    .color(p.text_muted),
                            );
                        });
                    });
            });

        if let Some(idx) = clicked_idx
            && let Some(chosen) = suggestions.get(idx).cloned()
        {
            replace_word_in_text(
                ui.ctx(),
                id,
                text,
                ui_state.word_start_byte,
                ui_state.word_end_byte,
                ui_state.word_start_char,
                &chosen,
            );
            ui_state.open = false;
            ui_state.suggestions.clear();
            output.response.mark_changed();
        }
    }

    ui.ctx()
        .data_mut(|d| d.insert_temp(state_id, ui_state));
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_word_under_cursor_mid_text_and_ignores_slash_commands() {
        let txt = "Please regene this /claude path/to/file";
        let w = word_under_cursor(txt, 13).expect("should extract partial word");
        assert_eq!(w.4, "regene");
        assert_eq!(&txt[w.0..w.1], "regene");

        assert!(word_under_cursor("/claude", 7).is_none());
        assert!(word_under_cursor("foo/bar", 7).is_none());
        assert!(word_under_cursor("a", 1).is_none());
    }

    #[test]
    fn suggests_english_completions_and_autocorrects_common_typos_with_case() {
        let s1 = suggestions_for_word(None, "teh");
        assert!(s1.iter().any(|s| s == "the"), "expected 'the' for 'teh', got {s1:?}");

        let s2 = suggestions_for_word(None, "Tomor");
        assert!(
            s2.iter().any(|s| s == "Tomorrow"),
            "expected capitalized 'Tomorrow', got {s2:?}"
        );

        let s3 = suggestions_for_word(None, "recieve");
        assert_eq!(s3.first().map(String::as_str), Some("receive"));
    }

    #[test]
    fn context_vocabulary_prioritizes_session_terms() {
        feed_context_text(991122, "Testing Margaret Thatcher quantization pipeline in Orchord.");
        let s = suggestions_for_word(None, "quantiz");
        assert!(
            s.iter().any(|w| w == "quantization"),
            "expected context word 'quantization', got {s:?}"
        );
    }

    #[cfg(windows)]
    #[test]
    fn windows_spellchecker_query_returns_cleanly_without_panic() {
        if let Ok(res) = win32_spell::sync_check_for_test("recieve") {
            assert!(res.misspelled);
            assert!(
                res.suggestions.iter().any(|s| s.eq_ignore_ascii_case("receive"))
                    || res.autocorrect.as_deref() == Some("receive"),
                "expected 'receive' from Windows ISpellChecker, got {res:?}"
            );
        }
    }
}
