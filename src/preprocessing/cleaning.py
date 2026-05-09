import re
import html
from ekphrasis.classes.preprocessor import TextPreProcessor
from ekphrasis.classes.tokenizer import SocialTokenizer
from ekphrasis.dicts.emoticons import emoticons

text_processor = TextPreProcessor(
    normalize=['url', 'email', 'phone', 'user'],
    annotate={},
    fix_html=True,
    segmenter="twitter",
    corrector="twitter",
    unpack_hashtags=True,
    unpack_contractions=True,
    spell_correct_elong=True,   # amazinggg → amazing
    tokenizer=SocialTokenizer(lowercase=True).tokenize,
    dicts=[emoticons]
)

def clean_tweet(text: str) -> str:
    """
    Cleans a raw tweet string.
    """
    tokens = text_processor.pre_process_doc(text)
    text = ' '.join(tokens)

    # Decode HTML entities &amp; -> & , &lt; -> <
    text = html.unescape(text)

    # Remove <url> resulting from text_processor
    text = re.sub(r'<url>', '', text)
    
    # Remove URLs (http, https, www)
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove mentions (@username)
    text = re.sub(r'@\w+', '', text)

    # Strip # but keep the word (#earthquake -> earthquake)
    text = re.sub(r'#(\w+)', r'\1', text)

    # Lowercase
    text = text.lower()

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text
