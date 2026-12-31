import pytest

from gateway.complexity import classify


@pytest.mark.parametrize("prompt", [
    "Reverse the string 'gateway' and output only the result.",
    "How many times does the letter 'r' appear in the word 'strawberry'? Number only.",
    "Spell 'cache' backwards.",
    "Is 'level' a palindrome?",
    "Count the vowels in 'education'.",
    "How many letters are in the word 'cat'?",
    "Give me an anagram of 'listen'.",
    "Reversing the text 'abc' gives what?",
])
def test_character_level_prompts_are_complex(prompt):
    label, reasons = classify({"messages": [{"role": "user", "content": prompt}]})
    assert label == "complex", prompt


@pytest.mark.parametrize("prompt", [
    "How many days are in a leap year?",
    "How many people live in Canada?",
    "What is the reverse of a hash function used for?",
    "Tell me about spelling bees.",
    "What is the capital of Japan?",
    "Translate 'thank you' to Spanish.",
    "Who wrote Hamlet?",
])
def test_ordinary_prompts_stay_simple(prompt):
    assert classify({"messages": [{"role": "user", "content": prompt}]})[0] == "simple", prompt
