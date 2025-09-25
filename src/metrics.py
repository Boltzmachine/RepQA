import re
import json
# import nltk
import spacy
# from nltk.tokenize import sent_tokenize, word_tokenize
# nltk.download('punkt_tab')

nlp = spacy.load("en_core_web_sm")

def count_syllables(word):
    """Estimate the number of syllables in a word."""
    word = word.lower()
    vowels = "aeiouy"
    count = 0
    prev_char = ""

    for i, char in enumerate(word):
        if char in vowels and (prev_char not in vowels):
            count += 1
        prev_char = char

    # Remove silent 'e' at the end of a word
    if word.endswith("e") and count > 1:
        count -= 1

    return max(1, count)  # Ensure at least 1 syllable per word


def flesch_kincaid_grade(text, return_charmaps=False):
    """Calculate the Flesch-Kincaid Grade Level for a given text."""
    sentences = sentences_raw = re.split(r'[.!?]', text)  # Split by sentence-ending punctuation
    # find sentences charmaps
    sentence_offsets = []
    start = 0
    for sentence in sentences:
        start = text.index(sentence, start)
        end = start + len(sentence)
        sentence_offsets.append((start, end))
        start = end
    sentences = [s.strip() for s in sentences if s.strip()]  # Remove empty strings
    sentences_map_nonempty = []
    i_sentence = 0
    for sentence in sentences_raw:
        if sentence.strip():
            sentences_map_nonempty.append(i_sentence)
            i_sentence += 1
        else:
            sentences_map_nonempty.append(i_sentence)
    assert i_sentence == len(sentences)
            
    words = [(m.group(), m.start(), m.end()) for m in re.finditer(r'\b\w+\b', text)]

    num_words = len(words)
    num_sentences = len(sentences)
    
    num_words_in_each_sentence = [0] * len(sentences)
    num_words_charmaps = []
    num_syllables_charmaps = []
    for word in words:
        which_sentence = None
        for i, sentence in enumerate(sentence_offsets):
            if word[1] >= sentence[0] and word[2] <= sentence[1]:
                which_sentence = i
                break
        if which_sentence is None:
            which_sentence = 0
            open("error.txt", "a").write(f"Error: {word[0]} not in any sentence {text}\n")
        which_sentence = sentences_map_nonempty[which_sentence]

        num_words_in_each_sentence[which_sentence] += 1
        num_words_charmaps.append((word[1], word[2], which_sentence))
        num_syllables_charmaps.append((word[1], word[2], count_syllables(word[0])))
    num_words_charmaps = [(word[0], word[1], num_words_in_each_sentence[word[2]]) for word in num_words_charmaps]

    # Count total syllables
    num_syllables = sum(item[2] for item in num_syllables_charmaps)

    # Compute the Flesch-Kincaid Grade Level
    asl = num_words / (1e-7 + num_sentences)  # Average Sentence Length
    asw = num_syllables / (1e-7 + num_words)  # Average Syllables per Word
    grade_level = (0.39 * asl) + (11.8 * asw) - 15.59
    if return_charmaps:
        return grade_level, num_syllables_charmaps
        # {
        #     "syllables": num_syllables_charmaps,
        #     "words_in_sentence": num_words_charmaps,
        # }
    return grade_level


MEDICAL_TERMS = json.load(open("data/user_medical_terms.json", "rb"))
max_jaron_len = 0
for i, jargon in enumerate(MEDICAL_TERMS):
    tokenized_jargon = nlp(jargon)
    max_jaron_len = max(max_jaron_len, len(tokenized_jargon))
    lemma = " ".join([token.lemma_.lower() for token in tokenized_jargon])
    MEDICAL_TERMS[i] = lemma


def professional_language_score(text, return_charmaps=False, _print=False):
    doc = nlp(text)
    spans = []
    tokens = list(doc)

    for i in range(len(tokens)):
        for j in range(i + 1, min(i + max_jaron_len + 1, len(tokens) + 1)):
            span = tokens[i:j]
            span_lemma = " ".join(t.lemma_.lower() for t in span)
            if span_lemma in MEDICAL_TERMS:
                if _print:
                    print(span_lemma)
                start_char = span[0].idx
                end_char = span[-1].idx + len(span[-1])
                spans.append((start_char, end_char))

    pls = len(spans) / (1e-8 + len(tokens)) * 1000# * 10
    if return_charmaps:
        return pls, spans
    return pls


if __name__ == "__main__":
    # text = "You can read the nutrition label to find heart healthy foods, which typically do not have saturated fats or high sodium (salt) levels. You can also quickly look for AHA's Heart-Check mark, which indicates the food has been reviewed by the AHA."
    text = "Answer in Prescription weight management medications aretypically recommended for adults with a body mass index (BMI) of 30 or higher (classified as obese), or a BMI of 27 or higher (classified as overweight) accompanied by at least one weight-related health condition, such as type 2 diabetes or hypertension. These medications should be used in conjunction with lifestyle changes, including a reduced-calorie diet and increasedphysical activity. It's essential to consult a healthcare professional to determine the most appropriate treatment based on individual health needs."
    score = professional_language_score(text, return_charmaps=True)
    print(score)
