"""Text preprocessing shared by the notebook and app.py.

Copied 1:1 from NLPcoursework_BERTweet.ipynb (sections 5.1, 5.2 and 8.2), so that the saved
TF-IDF models and BERTweet get exactly the same input as during training.
If you change the preprocessing in the notebook, change it here as well.
"""
import html
import re
from collections import Counter

import nltk
import pandas as pd
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TweetTokenizer


def ensure_nltk_resources():
    for resource in ("punkt", "punkt_tab", "stopwords", "wordnet"):
        nltk.download(resource, quiet=True)


class Preprocessor:
  HASHTAG_PATTERN = re.compile(r"#\w+")
  EMAIL_PATTERN = re.compile(r"\S{1,64}@[a-zA-Z]+\.[a-z]+")
  LINK_PATTERN = re.compile(r"\bhttps?://[^\s[\]{}<>|]+")
  USER_PATTERN = re.compile(r"@\w+")
  SPECIAL_CHAR_PATTERN = re.compile(r"[^\w\s_]+|_")
  DIGIT_PATTERN = re.compile(r"\d+")
  ASCII_PATTERN = re.compile(r"[^\x00-\x7F]+")

  def hashtagextractor(self, strinput):
    return ",".join(self.HASHTAG_PATTERN.findall(strinput))

  def emailextractor(self, strinput):
    return ",".join(self.EMAIL_PATTERN.findall(strinput))

  def extractlinks(self, strinput):
    return ",".join(self.LINK_PATTERN.findall(strinput))

  def extractusernames(self, strinput):
    return ",".join(self.USER_PATTERN.findall(strinput))

  def remove_email(self, strinput):
    return self.EMAIL_PATTERN.sub("", strinput)

  def replace_usernames(self, strinput):
    return self.USER_PATTERN.sub("USER", strinput)

  def replacelinks(self, strinput):
    return self.LINK_PATTERN.sub("URL", strinput)

  def remove_special_characters(self, strinput):
    return self.SPECIAL_CHAR_PATTERN.sub("", strinput)

  def remove_digits(self, strinput):
    return self.DIGIT_PATTERN.sub("", strinput)

  # def remove_non_ascii_symbols(self, strinput):
  #   return self.ASCII_PATTERN.sub("", strinput)

  def to_lower(self, strinput):
    return strinput.lower()

  def remove_stop_words(self, strinput):
    tokens = nltk.word_tokenize(strinput)
    stopwords = nltk.corpus.stopwords.words("english")
    return [token for token in tokens if token.lower() not in stopwords]

  def clean_text(self, strinput):
    text = self.remove_email(strinput)
    text = self.replace_usernames(text)
    text = self.replacelinks(text)
    text = self.remove_special_characters(text)
    text = self.remove_digits(text)
    #text = self.remove_non_ascii_symbols(text)
    text = self.to_lower(text)
    return self.remove_stop_words(text)


class TweetPreprocessor:
  HASHTAG_PATTERN = re.compile(r"#\w+")
  EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
  LINK_PATTERN = re.compile(r"\b(?:https?://|www\.|pic\.twitter\.com/)\S+", re.IGNORECASE)
  USER_PATTERN = re.compile(r"@\w+")
  CAMEL_PATTERN = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[A-Za-z])(?=\d)")
  ELONGATION_PATTERN = re.compile(r"(\w)\1{2,}")
  TOKEN_PATTERN = re.compile(r"^(?=.*[a-z])[a-z0-9_]+$")

  EMOTICON_POS = re.compile(r"(?<!\w)(?:[:;=]-?[)\]dDpP]|<3|\^_?\^)")
  EMOTICON_NEG = re.compile(r"(?<!\w)(?:[:;=]'?-?[(\[/\\|]|D:)")
  EMOJI = {
    "emopos": "😀😃😄😁😊🙂😍🥰😘👍❤♥💕💯🔥🎉😎👏🙌",
    "emolaugh": "😂🤣😆😅",
    "emoneg": "😡😠🤬😢😭😞😔😩😫👎💔🤮😒🙄😤😑",
  }


  CONTRACTIONS = [
    (re.compile(r"\bwon'?t\b"), "will not"),
    (re.compile(r"\bcan'?t\b"), "can not"),
    (re.compile(r"\bain'?t\b"), "is not"),
    (re.compile(r"\b(\w+)n't\b"), r"\1 not"),
    (re.compile(r"'re\b"), " are"),
    (re.compile(r"'m\b"), " am"),
    (re.compile(r"'ll\b"), " will"),
    (re.compile(r"'ve\b"), " have"),
    (re.compile(r"'d\b"), " would"),
    (re.compile(r"'s\b"), ""),
  ]

  NEGATION_WORDS = {
    "dont", "doesnt", "didnt", "isnt", "arent", "wasnt", "werent", "havent",
    "hasnt", "hadnt", "wouldnt", "shouldnt", "couldnt", "cant", "wont", "aint",
    "nothing", "nobody", "never", "none",
  }

  KEEP_WORDS = {"not", "no", "nor", "but", "very", "too", "against", "only", "few", "more", "most"}

  EXTRA_STOPWORDS = {"im", "ive", "youre", "theyre", "thats", "u", "ur"}

  ENTITY_ALIASES = {
    "CallOfDutyBlackopsColdWar": ["Black Ops Cold War", "BlackOps", "Cold War", "CallOfDuty"],
    "WorldOfCraft": ["World of Warcraft", "Warcraft"],
    "TomClancysRainbowSix": ["Rainbow Six", "Rainbow 6", "R6", "RainbowSix"],
    "TomClancysGhostRecon": ["Ghost Recon", "GhostRecon", "Breakpoint"],
    "AssassinsCreed": ["Assassin's Creed", "Valhalla"],
    "ApexLegends": ["Apex"],
    "MaddenNFL": ["Madden"],
    "CallOfDuty": ["COD", "Warzone"],
    "Xbox(Xseries)": ["Series X"],
    "GrandTheftAuto(GTA)": ["GTAV", "GTA5"],
  }

  URL_TOKEN = "xxurl"
  USER_TOKEN = "xxuser"
  TARGET_TOKEN = "xxtarget"
  OTHER_TOKEN = "xxother"

  def __init__(self, replace_entity=True, lemmatize=True, entity_names=None):
    self.replace_entity = replace_entity
    self.lemmatize = lemmatize
    self.stopwords = (set(nltk.corpus.stopwords.words("english")) - self.KEEP_WORDS) | self.EXTRA_STOPWORDS
    self.tokenizer = TweetTokenizer(preserve_case=False)
    self.lemmatizer = WordNetLemmatizer()
    self.special_tokens = {self.URL_TOKEN, self.USER_TOKEN, self.TARGET_TOKEN, self.OTHER_TOKEN, *self.EMOJI}
    self.emoji_map = {ch: label for label, chars in self.EMOJI.items() for ch in chars}
    self._entity_cache = {}
    self._other_entity_cache = {}
    self.entity_names = tuple(dict.fromkeys(
      list(self.ENTITY_ALIASES) + (list(entity_names) if entity_names is not None else [])
    ))

  def hashtagextractor(self, strinput):
    return ",".join(self.HASHTAG_PATTERN.findall(strinput))

  def emailextractor(self, strinput):
    return ",".join(self.EMAIL_PATTERN.findall(strinput))

  def extractlinks(self, strinput):
    return ",".join(self.LINK_PATTERN.findall(strinput))

  def extractusernames(self, strinput):
    return ",".join(self.USER_PATTERN.findall(strinput))

  def count_exclamations(self, strinput):
    return strinput.count("!")

  def count_questions(self, strinput):
    return strinput.count("?")

  def count_caps_words(self, strinput):
    return len(re.findall(r"\b[A-Z]{3,}\b", strinput))

  def _entity_patterns(self, entity):
    if entity not in self._entity_cache:
      aliases, regexes = set(), []
      parts = re.findall(r"[^()]+", entity) + self.ENTITY_ALIASES.get(entity, [])
      for part in parts:
        compact = re.sub(r"[^a-z0-9]", "", part.lower())
        for alias in {compact, re.sub(r"\d+$", "", compact)}:
          if len(alias) >= 3:
            aliases.add(alias)
        words = self.CAMEL_PATTERN.sub(" ", part).split()
        words = [w for chunk in words for w in re.split(r"[\W_]+", chunk) if w]
        variants = [words, words[:-1]] if len(words) > 1 and words[-1].isdigit() and any(len(word) > 1 for word in words[:-1]) else [words]
        for variant in variants:
          if variant:
            regexes.append(r"[\W_]*".join(re.escape(w) for w in variant))
      pattern = re.compile(r"\b(?:" + "|".join(regexes) + r")\b", re.IGNORECASE) if regexes else None
      self._entity_cache[entity] = (aliases, pattern)
    return self._entity_cache[entity]

  def _other_entity_patterns(self, entity):
    if entity not in self._other_entity_cache:
      patterns = {}
      for other_entity in self.entity_names:
        if other_entity == entity:
          continue
        _, pattern = self._entity_patterns(other_entity)
        if pattern:
          patterns[pattern.pattern] = pattern
      self._other_entity_cache[entity] = sorted(
        patterns.values(), key=lambda pattern: len(pattern.pattern), reverse=True
      )
    return self._other_entity_cache[entity]

  def _is_entity(self, name, aliases):
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    for alias in aliases:
      if len(alias) > 4:
        if alias in compact:
          return True
        continue
      for match in re.finditer(re.escape(alias), name.lower()):
        start, end = match.span()
        starts_inside = start > 0 and name[start].islower() and name[start - 1].isalpha()
        ends_inside = end < len(name) and name[end - 1].islower() and name[end].islower()
        if not starts_inside and not ends_inside:
          return True
    return False

  def entity_users_report(self, df, text_col="Tweet", entity_col="Entity"):
    mentions = Counter(
      user
      for users_str in df[text_col].dropna().apply(self.extractusernames)
      for user in users_str.split(",")
      if user
    )
    rows = []
    for entity in df[entity_col].unique():
      aliases, _ = self._entity_patterns(entity)
      users = sorted((u for u in mentions if self._is_entity(u[1:], aliases)), key=mentions.get, reverse=True)
      rows.append({"Entity": entity, "unique_users": len(users),
                   "mentions": sum(mentions[u] for u in users), "users": users})
    return pd.DataFrame(rows).sort_values("mentions", ascending=False, ignore_index=True)

  def replace_links(self, strinput):
    return self.LINK_PATTERN.sub(f" {self.URL_TOKEN} ", strinput)

  def remove_email(self, strinput):
    return self.EMAIL_PATTERN.sub(" ", strinput)

  def replace_usernames(self, strinput, aliases=(), other_patterns=()):
    def repl(match):
      username = match.group()[1:]
      if aliases and self._is_entity(username, aliases):
        return f" {self.TARGET_TOKEN} "
      if any(pattern.search(username) for pattern in other_patterns):
        return f" {self.OTHER_TOKEN} "
      return f" {self.USER_TOKEN} "
    return self.USER_PATTERN.sub(repl, strinput)

  def split_hashtags(self, strinput, aliases=(), other_patterns=()):
    def repl(match):
      tag = match.group()[1:]
      if aliases and self._is_entity(tag, aliases):
        return f" {self.TARGET_TOKEN} "
      if any(pattern.search(tag) for pattern in other_patterns):
        return f" {self.OTHER_TOKEN} "
      return " " + self.CAMEL_PATTERN.sub(" ", tag) + " "
    return self.HASHTAG_PATTERN.sub(repl, strinput)

  def replace_entity_name(self, strinput, pattern):
    return pattern.sub(f" {self.TARGET_TOKEN} ", strinput) if pattern else strinput

  def replace_other_entity_names(self, strinput, patterns):
    for pattern in patterns:
      strinput = pattern.sub(f" {self.OTHER_TOKEN} ", strinput)
    return strinput

  def replace_emoticons(self, strinput):
    text = self.EMOTICON_POS.sub(" emopos ", strinput)
    text = self.EMOTICON_NEG.sub(" emoneg ", text)
    return "".join(f" {self.emoji_map[ch]} " if ch in self.emoji_map else ch for ch in text)

  def expand_contractions(self, strinput):
    text = strinput.lower().replace("’", "'").replace("`", "'")
    for pattern, replacement in self.CONTRACTIONS:
      text = pattern.sub(replacement, text)
    return text

  def reduce_elongation(self, strinput):
    return self.ELONGATION_PATTERN.sub(r"\1\1", strinput)

  def lemmatize_token(self, token):
    if token in self.special_tokens:
      return token
    lemma = self.lemmatizer.lemmatize(token, pos="v")
    return lemma if lemma != token else self.lemmatizer.lemmatize(token, pos="n")

  def normalize_tokens(self, tokens):
    result = []
    for token in tokens:
      token = token.replace("'", "")
      if token in self.NEGATION_WORDS:
        token = "not"
      if token not in self.special_tokens and (not self.TOKEN_PATTERN.match(token) or token in self.stopwords):
        continue
      result.append(self.lemmatize_token(token) if self.lemmatize else token)
    return result

  def clean_text(self, strinput, entity=None):
    if not isinstance(strinput, str):
      return []
    aliases, pattern = self._entity_patterns(entity) if (entity and self.replace_entity) else ((), None)
    other_patterns = self._other_entity_patterns(entity) if (entity and self.replace_entity) else ()
    text = html.unescape(strinput)
    text = self.replace_links(text)
    text = self.remove_email(text)
    text = self.replace_usernames(text, aliases, other_patterns)
    text = self.split_hashtags(text, aliases, other_patterns)
    text = self.replace_entity_name(text, pattern)
    text = self.replace_other_entity_names(text, other_patterns)
    text = self.replace_emoticons(text)
    text = self.expand_contractions(text)
    text = self.reduce_elongation(text)
    tokens = self.tokenizer.tokenize(text)
    return self.normalize_tokens(tokens)


# --- BERTweet input (section 8.2) ---
# Same camelCase splitting rule as in TweetPreprocessor: "TomClancysRainbowSix" -> "Tom Clancys Rainbow Six"
ENTITY_CAMEL_PATTERN = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[A-Za-z])(?=\d)")


def entity_to_text(entity):
    return ENTITY_CAMEL_PATTERN.sub(" ", str(entity)).replace("_", " ").strip()


def prepare_tweet(text):
    # Only HTML entities are decoded (&amp; -> &); the rest is done by BERTweet's normalizer
    return html.unescape(str(text)).strip()
