"""
HotpotQA Benchmark for LiveRAG.

Evaluates answer quality on multi-hop and single-hop questions using:
  - Exact Match (EM)
  - Token-level F1
  - Answer relevance (keyword overlap)

Two modes:
  "fallback" — no LLM, purely extractive retrieval
  "llm"      — full LLM synthesis (requires OPENAI_API_KEY)

30 embedded questions (10 single-hop, 10 bridge, 10 comparison) mean the
benchmark works completely offline.  An optional --download flag pulls the
full HotpotQA distractor dev set from HuggingFace for a larger evaluation.
"""
from __future__ import annotations

import re
import sys
import os
import json
import time
import logging
import tempfile
import string
from collections import Counter
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

# ─── SCORING FUNCTIONS ────────────────────────────────────────────────────────

def normalize_answer(s: str) -> str:
    """Lowercase, remove articles, punctuation, extra whitespace."""
    s = s.lower()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = ''.join(c for c in s if c not in string.punctuation)
    s = ' '.join(s.split())
    return s


def compute_exact_match(prediction: str, ground_truth: str) -> int:
    """1 if normalised prediction == normalised ground truth, else 0."""
    return int(normalize_answer(prediction) == normalize_answer(ground_truth))


def compute_f1(prediction: str, ground_truth: str) -> float:
    """Token-level F1 between prediction and ground truth."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_answer_relevance(prediction: str, question: str) -> float:
    """
    Heuristic: fraction of non-trivial question words that appear in the answer.
    Captures whether the answer addresses the question topic at all.
    """
    stop = {
        'what', 'is', 'the', 'a', 'an', 'are', 'was', 'were', 'who', 'when',
        'where', 'which', 'how', 'did', 'do', 'does', 'of', 'in', 'for',
        'to', 'and', 'or', 'but', 'with', 'from', 'by', 'at', 'on', 'it',
        'that', 'this', 'be', 'been', 'between', 'vs', 'first', 'last',
    }
    q_words = set(re.findall(r'\w+', question.lower())) - stop
    if not q_words:
        return 1.0
    pred_words = set(re.findall(r'\w+', prediction.lower()))
    overlap = q_words & pred_words
    return len(overlap) / len(q_words)


# ─── EMBEDDED DATASET ─────────────────────────────────────────────────────────
# 30 questions: 10 single-hop, 10 bridge, 10 comparison.
# Supporting docs are sufficient to answer each question without external data.

EMBEDDED_QUESTIONS: List[Dict[str, Any]] = [

    # ── SINGLE-HOP (10) ───────────────────────────────────────────────────────

    {
        "id": "sh_01",
        "question": "In what year was the Eiffel Tower completed?",
        "answer": "1889",
        "type": "single_hop",
        "supporting_docs": [
            {
                "title": "Eiffel Tower",
                "text": (
                    "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars "
                    "in Paris, France. It is named after the engineer Gustave Eiffel, whose "
                    "company designed and built the tower from 1887 to 1889. It was constructed "
                    "as the entrance arch to the 1889 World's Fair. The tower is 330 metres "
                    "(1,083 ft) tall, about the same height as an 81-storey building."
                ),
            },
        ],
    },

    {
        "id": "sh_02",
        "question": "What element has the chemical symbol Au?",
        "answer": "gold",
        "type": "single_hop",
        "supporting_docs": [
            {
                "title": "Gold",
                "text": (
                    "Gold is a chemical element with the symbol Au (from Latin: aurum) and "
                    "atomic number 79. It is a bright, slightly orange-yellow, dense, soft, "
                    "malleable, and ductile metal in pure form. Chemically, gold is a transition "
                    "metal and a group 11 element."
                ),
            },
        ],
    },

    {
        "id": "sh_03",
        "question": "What is the capital of Japan?",
        "answer": "Tokyo",
        "type": "single_hop",
        "supporting_docs": [
            {
                "title": "Japan",
                "text": (
                    "Japan is an island country in East Asia. Tokyo is the capital and largest "
                    "city of Japan. Tokyo serves as Japan's economic, political and cultural "
                    "centre and is home to the Japanese government and the Imperial Palace. "
                    "The Greater Tokyo Area is the most populous metropolitan area in the world."
                ),
            },
        ],
    },

    {
        "id": "sh_04",
        "question": "How many bones are in the adult human body?",
        "answer": "206",
        "type": "single_hop",
        "supporting_docs": [
            {
                "title": "Human skeleton",
                "text": (
                    "The human skeleton is the internal framework of the human body. The adult "
                    "human skeleton consists of 206 bones. At birth, the human skeleton consists "
                    "of over 270 bones, but as a person grows, many of these fuse together. "
                    "Bones support and protect the various organs of the body."
                ),
            },
        ],
    },

    {
        "id": "sh_05",
        "question": "In what city was William Shakespeare born?",
        "answer": "Stratford-upon-Avon",
        "type": "single_hop",
        "supporting_docs": [
            {
                "title": "William Shakespeare",
                "text": (
                    "William Shakespeare was an English playwright, poet and actor. He is widely "
                    "regarded as the greatest writer in the English language and the world's "
                    "greatest dramatist. Shakespeare was born and raised in Stratford-upon-Avon, "
                    "Warwickshire. At the age of 18, he married Anne Hathaway."
                ),
            },
        ],
    },

    {
        "id": "sh_06",
        "question": "What is the largest planet in the solar system?",
        "answer": "Jupiter",
        "type": "single_hop",
        "supporting_docs": [
            {
                "title": "Jupiter",
                "text": (
                    "Jupiter is the fifth planet from the Sun and the largest in the Solar System. "
                    "It is a gas giant with a mass more than two and a half times that of all the "
                    "other planets in the Solar System combined, and slightly less than one "
                    "one-thousandth the mass of the Sun. Jupiter is the largest planet in the "
                    "solar system."
                ),
            },
        ],
    },

    {
        "id": "sh_07",
        "question": "What country did Marie Curie come from originally?",
        "answer": "Poland",
        "type": "single_hop",
        "supporting_docs": [
            {
                "title": "Marie Curie",
                "text": (
                    "Marie Curie was a Polish and naturalised-French physicist and chemist who "
                    "conducted pioneering research on radioactivity. She was born Maria "
                    "Sklodowska in Warsaw, Poland, on 7 November 1867. She was the first woman "
                    "to win a Nobel Prize, the first person to win a Nobel Prize twice, and the "
                    "only person to win the Nobel Prize in two scientific fields."
                ),
            },
        ],
    },

    {
        "id": "sh_08",
        "question": "Which company developed the Python programming language?",
        "answer": "Python Software Foundation",
        "type": "single_hop",
        "supporting_docs": [
            {
                "title": "Python programming language",
                "text": (
                    "Python is a high-level, general-purpose programming language. Guido van "
                    "Rossum began working on Python in the late 1980s as a successor to the ABC "
                    "programming language. Python is managed by the Python Software Foundation, "
                    "a non-profit organization. The language was first released in 1991. Python "
                    "is consistently one of the most popular programming languages."
                ),
            },
        ],
    },

    {
        "id": "sh_09",
        "question": "What is the speed of light in a vacuum approximately?",
        "answer": "299,792,458 metres per second",
        "type": "single_hop",
        "supporting_docs": [
            {
                "title": "Speed of light",
                "text": (
                    "The speed of light in vacuum, commonly denoted c, is a universal physical "
                    "constant equal to exactly 299,792,458 metres per second "
                    "(approximately 300,000 kilometres per second). According to the special "
                    "theory of relativity, c is the upper limit for the speed at which "
                    "conventional matter or energy (and thus any signal carrying information) "
                    "can travel through space."
                ),
            },
        ],
    },

    {
        "id": "sh_10",
        "question": "What ocean is the largest by area?",
        "answer": "Pacific Ocean",
        "type": "single_hop",
        "supporting_docs": [
            {
                "title": "Pacific Ocean",
                "text": (
                    "The Pacific Ocean is the largest and deepest of Earth's five oceanic "
                    "divisions. It extends from the Arctic Ocean in the north to the Southern "
                    "Ocean in the south, and is bounded by the continents of Asia and "
                    "Australia in the west and the Americas in the east. At 165.25 million "
                    "square kilometres in area, this ocean covers about 46% of Earth's water "
                    "surface and about a third of its total surface area."
                ),
            },
        ],
    },

    # ── BRIDGE / MULTI-HOP (10) ───────────────────────────────────────────────

    {
        "id": "br_01",
        "question": "The creator of the Peanuts comic strip was born in which city?",
        "answer": "Minneapolis",
        "type": "bridge",
        "supporting_docs": [
            {
                "title": "Peanuts",
                "text": (
                    "Peanuts is a syndicated American comic strip written and illustrated by "
                    "Charles M. Schulz. The strip ran from October 2, 1950, to February 13, "
                    "2000. It features the characters Charlie Brown and his dog Snoopy. "
                    "Peanuts is one of the most popular and influential comic strips of all time."
                ),
            },
            {
                "title": "Charles M. Schulz",
                "text": (
                    "Charles Monroe Schulz was an American cartoonist and creator of the "
                    "Peanuts comic strip. He was born on November 26, 1922, in Minneapolis, "
                    "Minnesota. Schulz grew up in Saint Paul, Minnesota. His strip ran for "
                    "nearly 50 years and was translated into 21 languages."
                ),
            },
        ],
    },

    {
        "id": "br_02",
        "question": "Who directed the film that won the first Academy Award for Best Picture?",
        "answer": "William Wellman",
        "type": "bridge",
        "supporting_docs": [
            {
                "title": "Academy Award for Best Picture",
                "text": (
                    "The Academy Award for Best Picture is one of the Academy Awards presented "
                    "annually by the Academy of Motion Picture Arts and Sciences (AMPAS). "
                    "The first winner of Best Picture at the 1st Academy Awards ceremony held "
                    "on May 16, 1929, was Wings, a 1927 silent war film."
                ),
            },
            {
                "title": "Wings (1927 film)",
                "text": (
                    "Wings is a 1927 American pre-Code silent war film directed by William A. "
                    "Wellman and produced by Lucien Hubbard for Paramount Pictures. The film "
                    "stars Clara Bow, Charles 'Buddy' Rogers, Richard Arlen, and Gary Cooper "
                    "in an early supporting role. Wings was the first winner of the Academy "
                    "Award for Best Picture."
                ),
            },
        ],
    },

    {
        "id": "br_03",
        "question": "The author of '1984' attended which university?",
        "answer": "Eton College",
        "type": "bridge",
        "supporting_docs": [
            {
                "title": "1984 (novel)",
                "text": (
                    "Nineteen Eighty-Four (also published as 1984) is a dystopian social "
                    "science fiction novel and cautionary tale written by English author "
                    "George Orwell. It was published on 8 June 1949 by Secker & Warburg as "
                    "Orwell's ninth and final book completed in his lifetime."
                ),
            },
            {
                "title": "George Orwell",
                "text": (
                    "Eric Arthur Blair, better known by his pen name George Orwell, was an "
                    "English novelist, essayist, journalist and critic. He was born on 25 June "
                    "1903 in Motihari, India. Orwell attended Eton College on a scholarship. "
                    "He is known for his sharp wit and allegorical novels, most notably Animal "
                    "Farm (1945) and Nineteen Eighty-Four (1949)."
                ),
            },
        ],
    },

    {
        "id": "br_04",
        "question": "What country is the headquarters of the company that manufactures the iPhone?",
        "answer": "United States",
        "type": "bridge",
        "supporting_docs": [
            {
                "title": "iPhone",
                "text": (
                    "The iPhone is a line of smartphones designed and marketed by Apple Inc. "
                    "The first-generation iPhone was announced by Apple CEO Steve Jobs on "
                    "January 9, 2007. The iPhone runs Apple's iOS mobile operating system and "
                    "is one of the best-selling products in history."
                ),
            },
            {
                "title": "Apple Inc.",
                "text": (
                    "Apple Inc. is an American multinational technology company headquartered "
                    "in Cupertino, California, United States. Apple was founded in 1976 by "
                    "Steve Jobs, Steve Wozniak, and Ronald Wayne. It is the world's largest "
                    "technology company by revenue and one of the world's most valuable companies."
                ),
            },
        ],
    },

    {
        "id": "br_05",
        "question": "The physicist who developed the theory of general relativity was born in which country?",
        "answer": "Germany",
        "type": "bridge",
        "supporting_docs": [
            {
                "title": "General relativity",
                "text": (
                    "General relativity, also known as the general theory of relativity, is the "
                    "geometric theory of gravitation published by Albert Einstein in 1915. It is "
                    "the current description of gravitation in modern physics and forms the basis "
                    "of current cosmological models of a consistent expanding universe."
                ),
            },
            {
                "title": "Albert Einstein",
                "text": (
                    "Albert Einstein was a German-born theoretical physicist who is widely held "
                    "to be one of the greatest and most influential scientists of all time. He "
                    "was born on 14 March 1879 in Ulm, in the Kingdom of Württemberg in the "
                    "German Empire. He developed the theory of relativity, one of the two pillars "
                    "of modern physics."
                ),
            },
        ],
    },

    {
        "id": "br_06",
        "question": "What city does the river that flows through Vienna empty into the sea near?",
        "answer": "Sulina",
        "type": "bridge",
        "supporting_docs": [
            {
                "title": "Vienna",
                "text": (
                    "Vienna is the capital, largest city, and one of nine states of Austria. "
                    "Vienna is Austria's most populous city, with about two million inhabitants, "
                    "and its cultural, economic, and political centre. The River Danube flows "
                    "through Vienna. The Danube is the second-longest river in Europe."
                ),
            },
            {
                "title": "Danube",
                "text": (
                    "The Danube is the second-longest river in Europe, originating in the Black "
                    "Forest region of Germany and flowing roughly eastward for 2,860 km, passing "
                    "through or bordering ten countries before emptying into the Black Sea via "
                    "the Danube Delta in Romania. The main outlet at Sulina is the northernmost "
                    "of three channels in the delta."
                ),
            },
        ],
    },

    {
        "id": "br_07",
        "question": "The monarch who commissioned the Versailles palace was king of which country?",
        "answer": "France",
        "type": "bridge",
        "supporting_docs": [
            {
                "title": "Palace of Versailles",
                "text": (
                    "The Palace of Versailles is a royal château in Versailles, in the "
                    "Île-de-France region of France. It was the principal royal residence of "
                    "France from 1682, when Louis XIV moved from Paris, until the royal family "
                    "was forced to return to the capital in October 1789. The palace was built "
                    "and expanded by Louis XIV."
                ),
            },
            {
                "title": "Louis XIV",
                "text": (
                    "Louis XIV, also known as Louis the Great or the Sun King, was King of "
                    "France from 14 May 1643 until his death in 1715. His reign of 72 years "
                    "and 110 days is the longest recorded of any monarch of a major country in "
                    "European history. Louis XIV commissioned the expansion of the Palace of "
                    "Versailles and moved the French court there."
                ),
            },
        ],
    },

    {
        "id": "br_08",
        "question": "The company that developed the Windows operating system is headquartered in which U.S. state?",
        "answer": "Washington",
        "type": "bridge",
        "supporting_docs": [
            {
                "title": "Windows",
                "text": (
                    "Microsoft Windows is a group of several proprietary graphical operating "
                    "system families developed and marketed by Microsoft. The first version of "
                    "Windows was released in 1985. Windows is the most popular desktop operating "
                    "system in the world, with market share of about 72%."
                ),
            },
            {
                "title": "Microsoft",
                "text": (
                    "Microsoft Corporation is an American multinational technology corporation "
                    "headquartered in Redmond, Washington. It was founded by Bill Gates and Paul "
                    "Allen on April 4, 1975. Microsoft develops and licenses consumer and "
                    "enterprise software, services, devices, and solutions."
                ),
            },
        ],
    },

    {
        "id": "br_09",
        "question": "The inventor of the telephone later founded an institution that became which prestigious prize organization?",
        "answer": "National Geographic Society",
        "type": "bridge",
        "supporting_docs": [
            {
                "title": "Alexander Graham Bell",
                "text": (
                    "Alexander Graham Bell was a Scottish-born inventor, scientist, and engineer "
                    "who is credited with patenting the first practical telephone. Bell was born "
                    "on March 3, 1847, in Edinburgh, Scotland. He was also one of the co-founders "
                    "of the National Geographic Society in 1888 and served as its second president "
                    "from 1898 to 1903."
                ),
            },
            {
                "title": "Telephone",
                "text": (
                    "The telephone is a telecommunications device that permits two or more users "
                    "to conduct a conversation when they are too far apart to be heard directly. "
                    "Alexander Graham Bell was awarded the first United States patent for the "
                    "telephone on March 7, 1876. The telephone became one of the most widely "
                    "adopted communication devices in history."
                ),
            },
        ],
    },

    {
        "id": "br_10",
        "question": "The painter of the Mona Lisa was born in which Italian town?",
        "answer": "Vinci",
        "type": "bridge",
        "supporting_docs": [
            {
                "title": "Mona Lisa",
                "text": (
                    "The Mona Lisa is a half-length portrait painting by Italian artist Leonardo "
                    "da Vinci. It has been described as 'the best known, the most visited, the "
                    "most written about, the most sung about, the most parodied work of art in "
                    "the world'. The painting is housed at the Louvre Museum in Paris."
                ),
            },
            {
                "title": "Leonardo da Vinci",
                "text": (
                    "Leonardo di ser Piero da Vinci, known as Leonardo da Vinci, was an Italian "
                    "Renaissance polymath whose areas of interest included invention, drawing, "
                    "painting, sculpture, architecture, music, mathematics, engineering, literature, "
                    "anatomy, geology, astronomy, botany, palaeontology, and cartography. He was "
                    "born on 15 April 1452 in Vinci, Republic of Florence."
                ),
            },
        ],
    },

    # ── COMPARISON (10) ───────────────────────────────────────────────────────

    {
        "id": "cmp_01",
        "question": "Which is taller, the Burj Khalifa or the Empire State Building?",
        "answer": "Burj Khalifa",
        "type": "comparison",
        "supporting_docs": [
            {
                "title": "Burj Khalifa",
                "text": (
                    "The Burj Khalifa is a skyscraper in Dubai, United Arab Emirates. It is "
                    "the world's tallest structure, standing at 828 metres (2,717 ft). "
                    "Construction of the Burj Khalifa began in 2004 and the building opened "
                    "in January 2010."
                ),
            },
            {
                "title": "Empire State Building",
                "text": (
                    "The Empire State Building is a 102-story Art Deco skyscraper in Midtown "
                    "Manhattan, New York City. It stood as the world's tallest building from "
                    "1931 until 1970. The building has a roof height of 443 metres (1,454 ft) "
                    "and stands at 443 metres, significantly shorter than the Burj Khalifa."
                ),
            },
        ],
    },

    {
        "id": "cmp_02",
        "question": "Which country has a larger population, China or India?",
        "answer": "India",
        "type": "comparison",
        "supporting_docs": [
            {
                "title": "China",
                "text": (
                    "China, officially the People's Republic of China, is a country in East Asia. "
                    "It is the world's third-largest country by area. As of 2023, China's "
                    "population is approximately 1.4 billion people, making it one of the two "
                    "most populous countries in the world."
                ),
            },
            {
                "title": "India",
                "text": (
                    "India, officially the Republic of India, is a country in South Asia. "
                    "India is the most populous country in the world, with a population surpassing "
                    "1.44 billion people as of 2023, surpassing China. India is the seventh-largest "
                    "country by area and the largest democracy in the world."
                ),
            },
        ],
    },

    {
        "id": "cmp_03",
        "question": "Which planet is closer to the Sun, Mars or Venus?",
        "answer": "Venus",
        "type": "comparison",
        "supporting_docs": [
            {
                "title": "Mars",
                "text": (
                    "Mars is the fourth planet from the Sun and the second-smallest planet in "
                    "the Solar System, being larger than only Mercury. Mars has an average "
                    "orbital distance of about 228 million kilometres (1.52 astronomical units) "
                    "from the Sun."
                ),
            },
            {
                "title": "Venus",
                "text": (
                    "Venus is the second planet from the Sun. It is the brightest natural "
                    "object in Earth's night sky after the Moon. Venus is the second planet "
                    "from the Sun, orbiting at an average distance of 108 million kilometres "
                    "(0.72 astronomical units) — much closer than Mars."
                ),
            },
        ],
    },

    {
        "id": "cmp_04",
        "question": "Which came first, World War I or the Russian Revolution?",
        "answer": "World War I",
        "type": "comparison",
        "supporting_docs": [
            {
                "title": "World War I",
                "text": (
                    "World War I, also known as the First World War, was a global conflict that "
                    "began on 28 July 1914 with Austria-Hungary's declaration of war on Serbia. "
                    "The war lasted until November 11, 1918. It was one of the deadliest conflicts "
                    "in human history, with over 20 million deaths."
                ),
            },
            {
                "title": "Russian Revolution",
                "text": (
                    "The Russian Revolution was a period of political and social revolution across "
                    "the territory of the former Russian Empire. It began in 1917 during World War I "
                    "with the collapse of the tsarist autocracy. The February Revolution in "
                    "March 1917 (Julian calendar: February) overthrew the imperial government. "
                    "The Bolshevik October Revolution followed in November 1917."
                ),
            },
        ],
    },

    {
        "id": "cmp_05",
        "question": "Which runs faster, a cheetah or a horse at top speed?",
        "answer": "cheetah",
        "type": "comparison",
        "supporting_docs": [
            {
                "title": "Cheetah",
                "text": (
                    "The cheetah is a large cat native to Africa and central Iran. It is the "
                    "fastest land animal, capable of running at 80 to 130 km/h (50 to 80 mph). "
                    "The cheetah can accelerate from 0 to 100 km/h in approximately 3 seconds."
                ),
            },
            {
                "title": "Horse",
                "text": (
                    "The horse is a domesticated odd-toed ungulate mammal. The fastest horse "
                    "breeds have been recorded running at about 88 km/h (55 mph) over short "
                    "distances, significantly slower than a cheetah's top speed of 120 km/h. "
                    "Thoroughbreds are typically the fastest breed used in racing."
                ),
            },
        ],
    },

    {
        "id": "cmp_06",
        "question": "Which is older, the Great Wall of China or the Colosseum?",
        "answer": "Great Wall of China",
        "type": "comparison",
        "supporting_docs": [
            {
                "title": "Great Wall of China",
                "text": (
                    "The Great Wall of China is a series of fortifications built across the "
                    "historical northern borders of ancient Chinese states and Imperial China. "
                    "Its construction was begun as early as the 7th century BC during the Spring "
                    "and Autumn period, with major construction during the Qin dynasty (221 BC). "
                    "It is one of the most impressive architectural feats in history."
                ),
            },
            {
                "title": "Colosseum",
                "text": (
                    "The Colosseum is an oval amphitheatre in the centre of Rome, Italy. It is "
                    "the largest ancient amphitheatre ever built and is still the largest "
                    "standing amphitheatre in the world today. Construction of the Colosseum "
                    "began under Emperor Vespasian in 72 AD and was completed in 80 AD, making "
                    "it much younger than the Great Wall of China."
                ),
            },
        ],
    },

    {
        "id": "cmp_07",
        "question": "Which is longer, the Amazon River or the Nile?",
        "answer": "Nile",
        "type": "comparison",
        "supporting_docs": [
            {
                "title": "Amazon River",
                "text": (
                    "The Amazon River in South America is the largest river by discharge volume "
                    "of water in the world, and by some measures considered the longest, though "
                    "this is disputed. At about 6,400 km (3,976 mi) in length, it is "
                    "approximately the same length as the Nile. The Amazon carries more water "
                    "than any other river on Earth."
                ),
            },
            {
                "title": "Nile",
                "text": (
                    "The Nile is a major north-flowing river in northeastern Africa. It is "
                    "generally regarded as the longest river in the world, at a length of "
                    "approximately 6,650 km (4,130 mi), making it slightly longer than the "
                    "Amazon at around 6,400 km. The Nile flows through 11 countries."
                ),
            },
        ],
    },

    {
        "id": "cmp_08",
        "question": "Which has a higher atomic number, oxygen or nitrogen?",
        "answer": "oxygen",
        "type": "comparison",
        "supporting_docs": [
            {
                "title": "Oxygen",
                "text": (
                    "Oxygen is a chemical element with the symbol O and atomic number 8. It is "
                    "a member of the chalcogen group in the periodic table. Oxygen is a highly "
                    "reactive nonmetal and oxidising agent that readily forms compounds (notably "
                    "oxides) with most elements."
                ),
            },
            {
                "title": "Nitrogen",
                "text": (
                    "Nitrogen is a chemical element with the symbol N and atomic number 7. "
                    "Nitrogen is the lightest member of group 15 of the periodic table. At "
                    "standard conditions, two atoms of the element bond to form dinitrogen, a "
                    "colourless and odourless diatomic gas, N2. Nitrogen's atomic number of 7 "
                    "is one less than oxygen's atomic number of 8."
                ),
            },
        ],
    },

    {
        "id": "cmp_09",
        "question": "Which film was released earlier, Schindler's List or Jurassic Park?",
        "answer": "Jurassic Park",
        "type": "comparison",
        "supporting_docs": [
            {
                "title": "Schindler's List",
                "text": (
                    "Schindler's List is a 1993 American epic historical drama film directed and "
                    "produced by Steven Spielberg. It was released on December 15, 1993, in the "
                    "United States. The film won the Academy Award for Best Picture among seven "
                    "total Academy Awards."
                ),
            },
            {
                "title": "Jurassic Park (film)",
                "text": (
                    "Jurassic Park is a 1993 American science fiction action film directed by "
                    "Steven Spielberg. It was released in the United States on June 11, 1993, "
                    "several months before Schindler's List. Jurassic Park is based on the 1990 "
                    "novel of the same name by Michael Crichton."
                ),
            },
        ],
    },

    {
        "id": "cmp_10",
        "question": "Which has more strings, a violin or a guitar?",
        "answer": "guitar",
        "type": "comparison",
        "supporting_docs": [
            {
                "title": "Violin",
                "text": (
                    "The violin is a wooden chordophone (string instrument) in the violin family. "
                    "It is the smallest and thus highest-pitched instrument in the family. Most "
                    "violins have a hollow wooden body. The standard violin has four strings "
                    "tuned in perfect fifths: G, D, A, and E."
                ),
            },
            {
                "title": "Guitar",
                "text": (
                    "The guitar is a stringed musical instrument typically with six strings, "
                    "though variants may have four, seven, eight, ten, or twelve strings. "
                    "A standard acoustic or electric guitar has six strings, which is more "
                    "than the four strings found on a standard violin. Guitars are used across "
                    "many musical genres."
                ),
            },
        ],
    },
]


# ─── BENCHMARK RUNNER ─────────────────────────────────────────────────────────

class HotpotQABenchmark:
    """
    Runs HotpotQA-style questions through a LiveRAG instance and reports metrics.
    """

    def __init__(self, rag_instance=None, storage_dir: Optional[str] = None):
        """
        Args:
            rag_instance: A LiveRAG instance.  If None, a fresh one is created.
            storage_dir:  Storage directory for the LiveRAG instance.
        """
        if rag_instance is not None:
            self.rag = rag_instance
        else:
            # Import here to avoid circular dependency issues when run standalone
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from liverag import LiveRAG
            td = storage_dir or tempfile.mkdtemp(prefix="liverag_hotpotqa_")
            self.rag = LiveRAG(storage_dir=td)

    def _ingest_question_docs(self, question_data: Dict[str, Any]) -> None:
        """Ingest the supporting documents for a single question."""
        for doc in question_data["supporting_docs"]:
            doc_id = f"{question_data['id']}_{doc['title'][:20].replace(' ', '_')}"
            self.rag.ingest(doc["text"], doc_id=doc_id)

    def run_question(self, question_data: Dict[str, Any],
                     verbose: bool = False) -> Dict[str, Any]:
        """
        Ingest supporting documents, query LiveRAG, and evaluate the answer.

        Returns a dict with per-question metrics.
        """
        # Build an isolated LiveRAG instance that shares cached ML models
        # with the parent by reusing its vector_store and reranker backends.
        import tempfile
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from liverag import LiveRAG
        td = tempfile.mkdtemp(prefix="liverag_q_")
        rag = LiveRAG(storage_dir=td)
        # Share heavy pre-loaded ML models from the parent instance
        if hasattr(self.rag, 'vector_store') and self.rag.vector_store.backend != 'none':
            rag.vector_store._model = getattr(self.rag.vector_store, '_model', None)
        if hasattr(self.rag, 'reranker') and self.rag.reranker.backend != 'heuristic':
            rag.reranker._model = getattr(self.rag.reranker, '_model', None)

        # Ingest supporting docs
        for doc in question_data["supporting_docs"]:
            doc_id = f"{question_data['id']}_{doc['title'][:20].replace(' ', '_')}"
            rag.ingest(doc["text"], doc_id=doc_id)

        # Query
        t0 = time.time()
        try:
            result = rag.query(question_data["question"])
            answer = result.answer
            tier_used = result.tier_used
        except Exception as exc:
            logger.warning("Query failed for %s: %s", question_data["id"], exc)
            answer = ""
            tier_used = "error"
        latency_ms = (time.time() - t0) * 1000

        gold = question_data["answer"]
        em = compute_exact_match(answer, gold)
        f1 = compute_f1(answer, gold)
        relevance = compute_answer_relevance(answer, question_data["question"])

        # Trust-layer metrics
        trust = getattr(result, 'trust_validation', None) if tier_used != "error" else None
        self_eval = getattr(result, 'self_eval', None) if tier_used != "error" else None

        record = {
            "id": question_data["id"],
            "type": question_data["type"],
            "question": question_data["question"],
            "gold_answer": gold,
            "predicted_answer": answer,
            "tier_used": tier_used,
            "exact_match": em,
            "f1": round(f1, 4),
            "answer_relevance": round(relevance, 4),
            "latency_ms": round(latency_ms, 1),
            "grounding_score": trust.get("grounding_score", 0) if trust else 0,
            "citation_count": trust.get("citation_count", 0) if trust else 0,
            "citation_coverage": trust.get("citation_coverage", 0) if trust else 0,
            "should_abstain": trust.get("should_abstain", False) if trust else False,
            "trust_confidence": trust.get("final_confidence", 0) if trust else 0,
            "self_eval_confidence": self_eval.get("confidence", 0) if self_eval else 0,
            "self_eval_faithfulness": self_eval.get("faithfulness", 0) if self_eval else 0,
        }

        if verbose:
            status = "✓" if f1 > 0.3 else "✗"
            trust_str = f" gnd={record['grounding_score']:.2f}" if trust else ""
            print(f"  [{status}] {question_data['id']:8s} | EM={em} F1={f1:.2f}{trust_str} "
                  f"| Q: {question_data['question'][:55]}")

        return record

    def run(self, questions: Optional[List[Dict]] = None,
            verbose: bool = True,
            try_download: bool = False,
            max_questions: Optional[int] = None) -> Dict[str, Any]:
        """
        Run the full benchmark.

        Args:
            questions:      List of question dicts.  Defaults to EMBEDDED_QUESTIONS.
            verbose:        Print per-question results.
            try_download:   Attempt to download HotpotQA from HuggingFace.
            max_questions:  Limit total questions evaluated (useful for quick runs).

        Returns:
            Dict with per-question results and aggregate metrics.
        """
        if questions is None:
            if try_download:
                questions = self._try_download_hotpotqa() or EMBEDDED_QUESTIONS
            else:
                questions = EMBEDDED_QUESTIONS

        if max_questions is not None:
            questions = questions[:max_questions]

        llm_mode = "llm" if self.rag.llm_enabled else "fallback"
        if verbose:
            print(f"\nRunning HotpotQA benchmark ({len(questions)} questions, mode={llm_mode})")
            print("─" * 72)

        per_question_results = []
        t_start = time.time()
        for qdata in questions:
            record = self.run_question(qdata, verbose=verbose)
            per_question_results.append(record)

        total_time = time.time() - t_start

        # Aggregate metrics by question type
        def _agg(records):
            if not records:
                return {"em": 0.0, "f1": 0.0, "relevance": 0.0, "count": 0,
                        "avg_grounding": 0.0, "avg_trust_conf": 0.0,
                        "avg_citation_cov": 0.0, "abstain_rate": 0.0}
            n = len(records)
            return {
                "em": round(sum(r["exact_match"] for r in records) / n, 4),
                "f1": round(sum(r["f1"] for r in records) / n, 4),
                "relevance": round(
                    sum(r["answer_relevance"] for r in records) / n, 4
                ),
                "count": n,
                "avg_grounding": round(sum(r.get("grounding_score", 0) for r in records) / n, 4),
                "avg_trust_conf": round(sum(r.get("trust_confidence", 0) for r in records) / n, 4),
                "avg_citation_cov": round(sum(r.get("citation_coverage", 0) for r in records) / n, 4),
                "abstain_rate": round(sum(1 for r in records if r.get("should_abstain")) / n, 4),
            }

        by_type = {}
        for qtype in ("single_hop", "bridge", "comparison"):
            subset = [r for r in per_question_results if r["type"] == qtype]
            by_type[qtype] = _agg(subset)

        overall = _agg(per_question_results)

        summary = {
            "mode": llm_mode,
            "total_questions": len(per_question_results),
            "overall": overall,
            "by_type": by_type,
            "total_time_s": round(total_time, 2),
            "avg_latency_ms": round(
                sum(r["latency_ms"] for r in per_question_results) / max(len(per_question_results), 1),
                1,
            ),
            "per_question": per_question_results,
        }

        if verbose:
            print("\n" + "─" * 72)
            print(f"Overall — EM: {overall['em']:.3f}  F1: {overall['f1']:.3f}  "
                  f"Relevance: {overall['relevance']:.3f}")
            print(f"         Grounding: {overall['avg_grounding']:.3f}  "
                  f"Trust-conf: {overall['avg_trust_conf']:.3f}  "
                  f"Citation-cov: {overall['avg_citation_cov']:.3f}  "
                  f"Abstain: {overall['abstain_rate']:.0%}")
            print()
            for qtype, metrics in by_type.items():
                print(f"  {qtype:12s} — EM: {metrics['em']:.3f}  F1: {metrics['f1']:.3f}  "
                      f"Gnd: {metrics['avg_grounding']:.3f}  "
                      f"(n={metrics['count']})")
            print(f"\nTotal time: {total_time:.1f}s")

        return summary

    # ─── OPTIONAL HuggingFace DOWNLOAD ────────────────────────────────────────

    def _try_download_hotpotqa(self, max_questions: int = 100) -> Optional[List[Dict]]:
        """
        Try to download HotpotQA from HuggingFace datasets.
        Returns None on any failure (network, missing library, etc.).
        """
        try:
            from datasets import load_dataset  # type: ignore
            logger.info("Downloading HotpotQA distractor dev set from HuggingFace …")
            ds = load_dataset("hotpot_qa", "distractor", split="validation",
                              trust_remote_code=True)
            questions = []
            for item in ds:
                if len(questions) >= max_questions:
                    break
                try:
                    supporting = []
                    context = item.get("context", {})
                    titles = context.get("title", [])
                    sentences_list = context.get("sentences", [])
                    for title, sents in zip(titles, sentences_list):
                        supporting.append({
                            "title": title,
                            "text": " ".join(sents),
                        })
                    questions.append({
                        "id": item["id"],
                        "question": item["question"],
                        "answer": item["answer"],
                        "type": item.get("type", "bridge"),
                        "supporting_docs": supporting,
                    })
                except Exception:
                    continue
            logger.info("Downloaded %d questions from HotpotQA", len(questions))
            return questions if questions else None
        except Exception as exc:
            logger.info("HotpotQA download skipped (%s). Using embedded dataset.", exc)
            return None


# ─── CLI ENTRY POINT ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s | %(name)s | %(message)s")

    parser = argparse.ArgumentParser(description="HotpotQA benchmark for LiveRAG")
    parser.add_argument("--quick", action="store_true",
                        help="Run only 5 questions (smoke test)")
    parser.add_argument("--download", action="store_true",
                        help="Attempt to download HotpotQA from HuggingFace")
    parser.add_argument("--output", default=None,
                        help="Save results JSON to this path")
    args = parser.parse_args()

    bench = HotpotQABenchmark()
    results = bench.run(
        verbose=True,
        try_download=args.download,
        max_questions=5 if args.quick else None,
    )

    if args.output:
        with open(args.output, "w") as fh:
            json.dump(results, fh, indent=2)
        print(f"\nResults saved to {args.output}")
