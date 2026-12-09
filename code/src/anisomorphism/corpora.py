"""Corpora: the curated Yoruba adages, FLORES-200, and the synthetic generator.

The synthetic generator is retained because the submitted version used it for
all six languages; it is superseded by FLORES-200 (load_flores200) and by the
real adage benchmark (load_yoruba_adages).
"""
import os

import numpy as np

LANG_VOCAB = {
    'yoruba': {
        'nouns':   ['ọmọ','ilé','ọjọ','ẹyẹ','omi','orí','ara','ọrun','ayé','egbẹ',
                    'ẹnu','ojú','ẹsẹ','ìmọ̀','àṣà','ọ̀rọ̀','ìjọba','ẹbí','ìlú'],
        'verbs':   ['jẹ','lọ','wá','gbé','dé','ṣe','rí','mọ̀','fẹ́','jókòó'],
        'adverbs': ['púpọ̀','díẹ̀','kánkán','lẹ́ẹ̀kan','nigbagbogbo'],
        'connectors': ['àti','ṣùgbọ́n','nítorí','bí','tí','nígbàtí'],
        'proverbs': [
            'Bí a bá fẹ́ mọ ẹni tí ó dára, a wo ọ̀rẹ́ rẹ̀',
            'Ọmọ tí a kò kọ́ ní ilé a ó kọ́ ẹ ní ìta',
            'Àárọ̀ jẹ olówó, alẹ́ jẹ olóṣì',
            'Iná tí a ko pa yóò jó ilé',
            'Ẹni tí ó ba fi ọwọ́ kan ẹyẹ kò gbọdọ̀ tú u',
        ],
        'causal': [
            'Nítorí omi ò sí, ẹranko kú',
            'Nítorí ọjọ jẹ dára, àwa lọ sí ọjà',
            'Bí a bá ṣiṣẹ́, a ó jẹun',
        ],
    },
    'isizulu': {
        'nouns':   ['umuntu','abantu','indoda','inkosikazi','ingane','ikhaya','ilizwe',
                    'ubuntu','umsebenzi','umlando','isizwe','isikhathi','indlela'],
        'verbs':   ['hamba','thanda','bona','thetha','buya','funda','sebenza','phila'],
        'adverbs': ['kakhulu','ncane','manje','njalo','ngokukhulu'],
        'connectors': ['futhi','kodwa','ngoba','uma','noma','lapho'],
        'proverbs': [
            'Umuntu ngumuntu ngabantu',
            'Indlela ibuzwa kwabaphambili',
            'Injobo enhle ithungelwa ebandla',
            'Akukho nkosi ingenanduna',
            'Imbila yaswela umsila ngokuyalezela',
            'Isandla sihlamba esinye',
            'Umuthi omuhle ugotshwa usemanzi',
        ],
        'causal': [
            'Ngoba izulu liyana, abantu bahlala ekhaya',
            'Uma umuntu esebenza, uthola imali',
            'Ngoba indlela inde, hamba ngokukhulu',
        ],
    },
    'hausa': {
        'nouns':   ['mutum','mata','yaro','gida','ƙasa','ruwa','abinci','aiki',
                    'lokaci','hanya','rana','dare','lafiya','zuciya','kudi'],
        'verbs':   ['je','zo','yi','ga','san','so','ci','sha','zauna','tafi'],
        'adverbs': ['sosai','kaɗan','yanzu','koyaushe','da sauri'],
        'connectors': ['kuma','amma','domin','idan','ko','lokacin da'],
        'proverbs': [
            'Mutum ya fi dukiya',
            'Haƙuri maganin duniya',
            'Raba kanku da mugunta',
            'Komai yana da lokacin sa',
            'Duniya karkiya ce ta juyawa',
            'Gaskiya ta fi komai',
            'Ɗan adam bai san gobe ba',
        ],
        'causal': [
            'Domin ruwa ya ƙare, mutane sun sha wahala',
            'Idan ka yi aiki, za ka sami kuɗi',
            'Saboda lafiya ta yi kyau, mun yi murna',
        ],
    },
    'amharic': {
        'nouns':   ['sew','lijoch','bet','ager','wuha','megb','srra','gize',
                    'mengeda','tsehay','lelit','dehna','lib','genzeb'],
        'verbs':   ['hede','mta','adrrge','aye','awoke','felegge','belah','teta'],
        'adverbs': ['betam','tinish','ahun','igizeyabezaw','bkebr'],
        'connectors': ['ena','gn','lijitu','eskama','weyim','kehone'],
        'proverbs': [
            'Lijoch ye egziabher tsegga nachew',
            'Ahun yasazinal waga yellewim',
            'Tsehay wesdo bet yigebral',
            'Ye hager sew ye hager lib',
            'Betam kesadew wuha yiwedal',
            'Ke bet wuch hulu fiker ale',
        ],
        'causal': [
            'Lijitu wuha yellem sijilu hiwet kefetena',
            'Eskama tesrash, genzeb trestaleh',
            'Kehone dehna, anbesa mta',
        ],
    },
    'swahili': {
        'nouns':   ['mtu','watu','mtoto','nyumba','nchi','maji','chakula',
                    'kazi','wakati','njia','jua','usiku','afya','moyo','pesa'],
        'verbs':   ['kwenda','kuja','kufanya','kuona','kujua','kupenda',
                    'kula','kunywa','kukaa','kuishi'],
        'adverbs': ['sana','kidogo','sasa','daima','haraka'],
        'connectors': ['na','lakini','kwa sababu','ikiwa','au','wakati'],
        'proverbs': [
            'Umoja ni nguvu utengano ni udhaifu',
            'Haraka haraka haina baraka',
            'Haba na haba hujaza kibaba',
            'Mtaka cha mvunguni sharti ainame',
            'Asiyejua maandishi ni kama kipofu',
            'Mtu ni watu',
            'Usiku wa mwizi ni mfupi',
        ],
        'causal': [
            'Kwa sababu mvua haikuwa, watu walipata njaa',
            'Ikiwa utafanya kazi, utapata pesa',
            'Kwa sababu afya ni nzuri, tunafurahi',
        ],
    },
    'igbo': {
        'nouns':   ['mmadụ','ụmụ','nwoke','nwanyị','ụlọ','ala','mmiri','nri',
                    'ọrụ','oge','uzo','anyanwụ','abalị','ahụike','ego'],
        'verbs':   ['gaa','bia','mee','hụ','mara','hụọ','rie','ṅụọ','nọdụ'],
        'adverbs': ['nke ukwuu','obere','ugbu a','mgbe niile','osiso'],
        'connectors': ['na','mana','n’ihi na','ọ bụrụ','ma ọ bụ','mgbe'],
        'proverbs': [
            'Onye wetara oji wetara ndụ',
            'Egbe bere ugo bere nke si ibe ya ebela',
            'Ọ bụ n’oge mmiri si n’olu ya aga',
            'Ncheta bụ mmanụ nke echi',
            'Mmadụ bụ ibe ya',
            'Ihe onye metara ya na-ata ya',
        ],
        'causal': [
            'N’ihi na mmiri adịghị, ụmụ anụmanụ nwụọ',
            'Ọ bụrụ na ị rụọ ọrụ, ị ga-enweta ego',
            'N’ihi na ọdịdị mma, anyị na-añụrị ọchịchọ',
        ],
    },
}

# English translations aligned to each language's proverbs + causal sentences
ENGLISH_CORPUS = {
    'yoruba': {
        'proverbs': [
            'To know a good person, look at their friends',
            'A child not trained at home will be trained by the world',
            'Morning is wealthy but evening is poor',
            'A fire not extinguished will burn the house',
            'One who catches a bird must not let it go',
        ],
        'causal': [
            'Because there is no water, the animal died',
            'Because the weather is good, we went to the market',
            'If we work, we will eat',
        ],
    },
    'isizulu': {
        'proverbs': [
            'A person is a person through other people',
            'The road is asked from those who have gone before',
            'A good garment is sewn in the community',
            'There is no chief without an induna',
            'The rock rabbit lost its tail through procrastination',
            'One hand washes the other',
            'A good tree is bent while it is still young',
        ],
        'causal': [
            'Because it is raining, people stay at home',
            'If a person works, they earn money',
            'Because the road is long, travel with great care',
        ],
    },
    'hausa': {
        'proverbs': [
            'A person is worth more than wealth',
            'Patience is the remedy for the world',
            'Distance yourself from evil',
            'Everything has its time',
            'The world is a turning wheel',
            'Truth surpasses everything',
            'A person does not know tomorrow',
        ],
        'causal': [
            'Because the water ran out, people suffered',
            'If you work, you will get money',
            'Because health is good, we rejoiced',
        ],
    },
    'amharic': {
        'proverbs': [
            'Children are a blessing from God',
            'What has value today may have none tomorrow',
            'The sun sets and the house grows dark',
            'A countryman has the heart of the country',
            'One who drinks slowly drinks a lot of water',
            'Outside the house there is much love',
        ],
        'causal': [
            'Because there is no water, life became difficult',
            'If you work, you will receive money',
            'Because things went well, the lion came',
        ],
    },
    'swahili': {
        'proverbs': [
            'Unity is strength, separation is weakness',
            'Hurrying has no blessing',
            'Little by little fills up a measure',
            'One who wants something from the shelf must bend',
            'One who does not know writing is like a blind person',
            'A person is people',
            'A thief has a short night',
        ],
        'causal': [
            'Because there was no rain, people went hungry',
            'If you work, you will get money',
            'Because the health is good, we are happy',
        ],
    },
    'igbo': {
        'proverbs': [
            'One who brings kola brings life',
            'Let the eagle and the kite perch, if one says the other should not perch let its wing break',
            'It is in the flowing of water from the mouth that it goes',
            'Memory is the oil of tomorrow',
            'A person is their fellow person',
            'What a person has done comes back to them',
        ],
        'causal': [
            'Because there is no water, the animals died',
            'If you work, you will get money',
            'Because things are good, we are happy',
        ],
    },
}

def generate_corpus(lang, n_total=150, seed=42):
    """
    Generate a synthetic parallel corpus for the given African language.

    Parameters
    ----------
    lang     : str — one of 'yoruba','isizulu','hausa','amharic','swahili','igbo'
    n_total  : int — number of sentence pairs to generate
    seed     : int — random seed for reproducibility

    Returns
    -------
    src_sents : list[str] — sentences in the target African language
    en_sents  : list[str] — aligned English translations

    The corpus is built from:
      1. The curated proverb/causal seeds in LANG_VOCAB and ENGLISH_CORPUS
      2. Synthetic sentences constructed from the vocabulary lists
         using templates that respect the language's basic word-order typology.

    Linguistic design choices that affect the embedding geometry:
      - Tonal languages (Yorùbá, Hausa, Igbo, isiZulu) include diacritics →
        character n-gram TF-IDF captures these; word TF-IDF does not.
      - Agglutinative languages (isiZulu, Swahili) have long words with prefixes/
        suffixes → higher avg token length → different SVD spectrum.
      - VSO languages (Amharic) produce different bigram co-occurrence patterns
        than SVO English → greater spectral distortion δ_spec.
    """
    rng = np.random.default_rng(seed)
    vocab = LANG_VOCAB[lang]
    en_base = ENGLISH_CORPUS[lang]

    src, en = [], []

    # 1. Start with curated seeds
    for s, e in zip(vocab['proverbs'], en_base['proverbs']):
        src.append(s); en.append(e)
    for s, e in zip(vocab['causal'], en_base['causal']):
        src.append(s); en.append(e)

    # 2. Generate additional synthetic sentences via templates
    nouns   = vocab['nouns']
    verbs   = vocab['verbs']
    advs    = vocab['adverbs']
    conns   = vocab['connectors']

    # Language-specific word order templates
    templates_src = [
        lambda n,v,adv,conn: f"{n} {v} {adv}",
        lambda n,v,adv,conn: f"{conn} {n} {v}, {rng.choice(nouns)} {rng.choice(verbs)}",
        lambda n,v,adv,conn: f"{n} {rng.choice(nouns)} {v} {adv}",
        lambda n,v,adv,conn: f"{rng.choice(conns)} {n} {v}",
    ]
    templates_en = [
        lambda n,v,adv,conn: f"The {rng.choice(['person','community','child','leader'])} {rng.choice(['goes','works','learns','lives'])} {rng.choice(['greatly','quickly','wisely','together'])}",
        lambda n,v,adv,conn: f"{conn.capitalize()} the {rng.choice(['village','family','nation'])} {rng.choice(['prospers','struggles','grows'])}, {rng.choice(['we','they','people'])} {rng.choice(['rejoice','persist','endure'])}",
        lambda n,v,adv,conn: f"The {rng.choice(['elder','mother','youth'])} {rng.choice(['teaches','guides','protects'])} the {rng.choice(['community','children','future'])}",
        lambda n,v,adv,conn: f"Through {rng.choice(['patience','wisdom','unity','effort'])}, {rng.choice(['one','we','the people'])} {rng.choice(['overcomes','flourishes','endures'])}",
    ]
    while len(src) < n_total:
        n   = str(rng.choice(nouns))
        v   = str(rng.choice(verbs))
        adv = str(rng.choice(advs))
        con = str(rng.choice(conns))
        t   = int(rng.integers(0, len(templates_src)))
        src.append(templates_src[t](n, v, adv, con))
        en.append(templates_en[t](n, v, adv, con))

    src, en = src[:n_total], en[:n_total]
    return src, en

# Generate all corpora and store in a dict


DEFAULT_YORUBA_XLSX = os.path.join('data', 'yoruba_adages', 'Yoruba_adage.xlsx')
DEFAULT_FLORES_DIR = os.path.join('data', 'flores200')
LANGS = ['yoruba', 'isizulu', 'hausa', 'amharic', 'swahili', 'igbo']
FLORES_CODES = {'yoruba': 'yor_Latn', 'isizulu': 'zul_Latn', 'hausa': 'hau_Latn',
                'amharic': 'amh_Ethi', 'swahili': 'swh_Latn', 'igbo': 'ibo_Latn'}


def load_yoruba_adages(path=DEFAULT_YORUBA_XLSX):
    """
    Load the human-curated Yoruba adage benchmark (N=117).

    Column 2 holds the adage and column 3 the English meaning; the sheet has no
    proper header, so the label row is skipped explicitly.
    """
    import pandas as pd
    df = pd.read_excel(path, header=None)
    src, en = [], []
    for _, row in df.iterrows():
        a, b = row[2], row[3]
        if not isinstance(a, str) or not isinstance(b, str):
            continue
        a, b = a.strip(), b.strip()
        if not a or not b or a.lower().startswith('yoruba adage'):
            continue
        src.append(a)
        en.append(b)
    return src, en


def load_flores200(split='both', flores_dir=DEFAULT_FLORES_DIR):
    """
    n-way parallel FLORES-200 sentences for the six language pairs.

    split : 'dev' (997), 'devtest' (1012) or 'both' (2009, the default)

    FLORES is n-way parallel, so row i of every language file translates row i
    of eng_Latn; pairing is by line index. Rows empty in either language are
    dropped.
    """
    parts = {'dev': [('dev', 'dev')],
             'devtest': [('devtest', 'devtest')],
             'both': [('dev', 'dev'), ('devtest', 'devtest')]}[split]

    def read(sub, ext, code):
        p = os.path.join(flores_dir, sub, f'{code}.{ext}')
        if not os.path.exists(p):
            raise FileNotFoundError(
                f'{p} not found. Obtain FLORES-200 from '
                'https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz')
        with open(p, encoding='utf-8') as f:
            return [ln.rstrip('\n') for ln in f]

    en = []
    for sub, ext in parts:
        en += read(sub, ext, 'eng_Latn')
    out = {}
    for lang, code in FLORES_CODES.items():
        src = []
        for sub, ext in parts:
            src += read(sub, ext, code)
        assert len(src) == len(en), f'{lang}: {len(src)} vs {len(en)} lines'
        keep = [i for i in range(len(en)) if src[i].strip() and en[i].strip()]
        out[lang] = {'src': [src[i] for i in keep], 'en': [en[i] for i in keep],
                     'N': len(keep), 'code': code}
    return out


def load_original_corpora(yoruba_xlsx=DEFAULT_YORUBA_XLSX, n_synth=150):
    """
    The corpora the submitted version evaluated: the real 117-pair Yoruba adage
    benchmark plus five synthetic corpora. Revision R0 substituted the real
    Yoruba data; the notebook previously generated it synthetically too.
    """
    out = {}
    src, en = load_yoruba_adages(yoruba_xlsx)
    out['yoruba'] = {'src': src, 'en': en, 'N': len(src)}
    for lang in LANGS[1:]:
        s, e = generate_corpus(lang, n_total=n_synth)
        out[lang] = {'src': s, 'en': e, 'N': len(s)}
    return out
