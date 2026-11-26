"""
prompts.py - the 10 text prompts from report section 3.2.

The text is copied word for word from the report. Two prompts (Indian
classical and Bollywood) are flagged as Indian styles so that the evaluation
can check for genre bias separately (report section 5.1).
"""

PROMPTS = [
    {"id": 1, "genre": "Lo-fi", "slug": "lofi", "indian": False,
     "prompt": "Calm lo-fi hip hop beat with soft piano chords and rain sounds"},
    {"id": 2, "genre": "Indian classical", "slug": "indian_classical", "indian": True,
     "prompt": "Indian classical music with sitar melody and tabla rhythm, slow and peaceful"},
    {"id": 3, "genre": "Rock", "slug": "rock", "indian": False,
     "prompt": "Energetic rock song with distorted electric guitar riffs and heavy drums"},
    {"id": 4, "genre": "EDM", "slug": "edm", "indian": False,
     "prompt": "Upbeat electronic dance music with a strong bass drop and synth leads, 128 BPM"},
    {"id": 5, "genre": "Ambient", "slug": "ambient", "indian": False,
     "prompt": "Ambient space music with slow evolving synth pads and a dreamy atmosphere"},
    {"id": 6, "genre": "Jazz", "slug": "jazz", "indian": False,
     "prompt": "Smooth jazz with saxophone solo, walking double bass and brushed drums"},
    {"id": 7, "genre": "Orchestral", "slug": "orchestral", "indian": False,
     "prompt": "Epic cinematic orchestral music with strings, brass and timpani"},
    {"id": 8, "genre": "Bollywood", "slug": "bollywood", "indian": True,
     "prompt": "Festive Bollywood dance track with dhol beats and a catchy flute melody"},
    {"id": 9, "genre": "Acoustic", "slug": "acoustic", "indian": False,
     "prompt": "Gentle acoustic guitar fingerpicking melody, warm and relaxing"},
    {"id": 10, "genre": "Chiptune", "slug": "chiptune", "indian": False,
     "prompt": "Retro 8-bit video game music with fast arpeggios and a happy melody"},
]

# The five prompts used in the blind listening test (report Step 5).
# A mix of Western and Indian styles so that both are rated by listeners.
LISTENING_TEST_PROMPT_IDS = [1, 2, 3, 7, 8]

# Style prompts for hum-to-music. The first two are the examples from report Step 4.
HUM_STYLE_EXAMPLES = [
    "Festive Bollywood dance track with dhol and flute",
    "Epic orchestral film score with strings and brass",
    "Calm lo-fi hip hop beat with soft piano chords",
    "Retro 8-bit video game music with a happy melody",
]


def get_prompt(prompt_id: int) -> dict:
    """Return the prompt dictionary with the given id (1-10)."""
    for p in PROMPTS:
        if p["id"] == prompt_id:
            return p
    raise KeyError(f"No prompt with id {prompt_id}")


def get_by_slug(slug: str) -> dict:
    """Return the prompt dictionary with the given short name, e.g. 'jazz'."""
    for p in PROMPTS:
        if p["slug"] == slug:
            return p
    raise KeyError(f"No prompt with slug {slug!r}")
