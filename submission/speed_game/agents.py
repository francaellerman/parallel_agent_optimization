"""The city game's synthetic trace: three agents, each researching one city to live in.

Each agent has TURNS_PER_AGENT turns (the app game, app.py, uses the same format
with a different number of turns per agent). A turn is some pretend research followed by a
short message to the human that ends in a question:

  ("think", text)                          the agent reasoning, written at the chosen speed
  ("tool", call, latency_s, result)        a fake tool call: the call is written at the chosen
                                           speed, then the tool takes latency_s seconds no
                                           matter how fast the model is, and returns `result`
  message                                  what the human reads: 2-3 sentences + a question

Tokens (characters / 4) count everything the agent writes: thoughts, tool calls and the
message; tool results are not written by the agent. The last turn is a compact verdict
the human only has to confirm. The script doesn't depend on the answers (no model is
running); each turn's first thought quotes the human's previous answer.

First turns are staggered in length (San Francisco's is short) so the first questions arrive
about 25 s, 60 s and 70 s in at the base speed, not all at once.
Tool results are deliberately qualitative: this is a game, not real research.
"""

from __future__ import annotations

CHARS_PER_TOKEN = 4


def think(text: str) -> tuple:
    return ("think", text)


def tool(call: str, latency_s: float, result: str) -> tuple:
    return ("tool", call, latency_s, result)


def write(what: str, tokens: int) -> tuple:
    """A long output (a file, a draft) of `tokens` tokens; the page shows only `what` and progress."""
    return ("write", what, tokens)


AGENTS = [
    {"id": "sf", "name": "San Francisco", "turns": [
        {"steps": [
            think("Starting on San Francisco. Cost of living usually decides this one, so I'll check it first."),
            tool('search("San Francisco cost of living compared to other US cities")', 2.0,
                 "Consistently among the most expensive US cities; housing is the main driver."),
        ], "message": "San Francisco is one of the most expensive US cities, and rent is most of that. The central, "
                      "walkable neighborhoods with the best restaurants cost the most.",
           "question": "Would you pay a lot more rent to walk to great food and bars, or live farther out and save?"},
        {"steps": [
            think("Their answer on rent vs. walkability narrows things a lot. Next: nature. SF's selling point is "
                  "quick access to coast, redwoods and hills, so I'll check what's reachable without a car."),
            tool('search("hikes reachable by public transit from San Francisco")', 4.0,
                 "Lands End, the Presidio and Mount Sutro inside the city; Marin trails by bus or ferry."),
            think("Good, plenty without a car. Weather matters too: summers are foggy and cool on the west side "
                  "and sunnier in the east. Some people love that, some find it gloomy."),
            tool('fetch_page("sf neighborhoods microclimates guide")', 3.5,
                 "Sunset and Richmond: fog and cool summers. Mission and Potrero Hill: sunniest, warmest."),
            think("I'll combine nature and weather into one question, since they decide between the foggy "
                  "west side near the ocean and the sunny, busier east side."),
            tool('maps.route("Inner Sunset", "Lands End trailhead", mode="transit")', 2.5,
                 "About 30 minutes by bus."),
        ], "message": "You can reach ocean trails and the Presidio by bus, but the neighborhoods closest to them "
                      "are the foggiest. The sunny side (Mission, Potrero Hill) is busier and farther from the coast.",
           "question": "Foggy, quiet and near the ocean, or sunny and lively but a bus ride from nature?"},
        {"steps": [
            think("I have their budget and nature/weather preferences. Time to score San Francisco against them "
                  "and pick one neighborhood, keeping the summary short."),
            tool('compare(city="San Francisco", criteria=["cost", "nature", "nightlife", "restaurants"])', 4.0,
                 "Strong: nature, restaurants. Average: nightlife. Weak: cost."),
            think("Cost is the clear weakness; restaurants and nature are strengths. Best compromise: Inner "
                  "Sunset, near Golden Gate Park with good food and a bit cheaper than the Mission."),
        ], "message": "Verdict for San Francisco: great for nature and food, the most expensive of the three. "
                      "Best fit for you: Inner Sunset.",
           "question": "Keep San Francisco on the shortlist?"},
    ]},
    {"id": "nyc", "name": "New York City", "turns": [
        {"steps": [
            think("Starting on New York. It's the extreme of the three: the most nightlife and restaurants, small and "
                  "expensive apartments. The question is whether they want that intensity."),
            tool('search("New York City nightlife compared to other US cities")', 3.5,
                 "Widely seen as the most active US nightlife; many areas stay busy past 2 a.m."),
            think("Clear. Also check how getting home late works, since that shapes how people use the nightlife."),
            tool('fetch_page("NYC subway late night service")', 3.0,
                 "Subway runs 24 hours on most lines; trains less frequent overnight."),
            think("A 24-hour subway means late nights without a car. But it also means noise. I'll ask about "
                  "lifestyle first, then deal with cost."),
            tool('search("quiet residential neighborhoods New York near nightlife")', 3.5,
                 "Park Slope, Astoria and the Upper West Side: calmer streets, quick trips to busier areas."),
        ], "message": "New York has the most nightlife and restaurants of the three, with a 24-hour subway. "
                      "Calmer neighborhoods like Park Slope or Astoria are still a short ride away.",
           "question": "Do you want a city that's still going at 2 a.m., or calm streets with it nearby?"},
        {"steps": [
            think("Their nightlife answer helps place them. Now the hard part, cost: space per dollar varies a lot "
                  "between Manhattan, Brooklyn and Queens."),
            tool('search("NYC apartment size and rent Manhattan vs Brooklyn vs Queens")', 4.0,
                 "Manhattan: smallest and most expensive. Brooklyn and Queens: more space per dollar."),
            think("Many cheaper apartments are walk-ups without in-unit laundry, which people underestimate."),
            tool('fetch_page("NYC renting guide walk-ups laundry brokers")', 3.5,
                 "Older buildings: often walk-ups, shared or no laundry; good apartments rent quickly."),
            think("So the real trade-off: a small, older place in a great neighborhood, or more space with a "
                  "longer commute. Let me check a sample commute to make it concrete."),
            tool('maps.route("Astoria", "Midtown Manhattan", mode="transit")', 2.5,
                 "About 25 minutes by subway."),
        ], "message": "Space is the trade-off: Manhattan is small and pricey; Brooklyn and Queens give more room. "
                      "Cheaper places are often walk-ups without laundry.",
           "question": "Small walk-up in a great neighborhood, or more space with a longer commute?"},
        {"steps": [
            think("I have their nightlife and space preferences. Score New York and pick one neighborhood."),
            tool('compare(city="New York City", criteria=["cost", "nature", "nightlife", "restaurants"])', 4.0,
                 "Strong: nightlife, restaurants. Average: nature (big parks, beaches by subway). Weak: cost."),
            think("Unbeatable for nightlife and food, worst on cost and space. Astoria balances value and access."),
        ], "message": "Verdict for New York: the best nightlife and restaurants, the most expensive per square "
                      "foot. Best fit for you: Astoria.",
           "question": "Keep New York on the shortlist?"},
    ]},
    {"id": "chi", "name": "Chicago", "turns": [
        {"steps": [
            think("Starting on Chicago. It's usually the value pick: big-city restaurants and culture with lower "
                  "rent than the coasts. The obvious catch is winter."),
            tool('search("Chicago cost of living vs San Francisco and New York")', 3.5,
                 "Noticeably cheaper than both, especially housing."),
            think("Value is real. Now the restaurant scene, since that's a big part of Chicago's appeal."),
            tool('search("Chicago restaurant scene neighborhoods")', 4.0,
                 "Highly rated scene; West Loop for famous restaurants, Pilsen and Logan Square for neighborhood spots."),
            think("Two different styles: destination dining in the West Loop vs. casual local places. I'll check "
                  "the winter before asking anything, since it affects everything else."),
            tool('fetch_page("Chicago winter what to expect")', 3.0,
                 "Long, cold winters with snow and strong wind off the lake; summers warm and lively."),
            think("I'll lead with food, since it's the most fun question, and save winter for the next one."),
            tool('maps.route("Logan Square", "West Loop", mode="transit")', 2.5,
                 "About 20 minutes on the Blue Line."),
        ], "message": "Chicago is much cheaper than the coastal cities and has a great food scene: famous "
                      "restaurants in the West Loop and local spots in Pilsen and Logan Square.",
           "question": "Which matters more to you: well-known restaurants, or great casual places nearby?"},
        {"steps": [
            think("Their food answer points to a neighborhood. Now the big question for Chicago: the winter, "
                  "weighed against the lower cost and bigger apartments."),
            tool('search("Chicago apartment size rent compared to coastal cities")', 4.0,
                 "Similar rent buys noticeably more space than in SF or NYC."),
            think("And what's there in the warm months, since that's what people trade the winter for."),
            tool('search("Chicago summer lakefront beaches festivals")', 3.5,
                 "Lakefront trail and beaches; street festivals most summer weekends."),
            think("The trade-off is clear: a bigger, cheaper place and great summers, for long cold winters."),
        ], "message": "Rent here buys a lot more space than on the coasts, and summers on the lake are great. "
                      "The price is a long, cold, windy winter.",
           "question": "Would a cheaper, bigger place make up for long, cold winters?"},
        {"steps": [
            think("I have their food and winter answers. Score Chicago and pick a neighborhood."),
            tool('compare(city="Chicago", criteria=["cost", "nature", "nightlife", "restaurants"])', 4.0,
                 "Strong: cost, restaurants. Good: nightlife. Average: nature (lakefront, few mountains)."),
            think("Best value of the three with an excellent food scene. Logan Square fits their answers."),
        ], "message": "Verdict for Chicago: the best value, great restaurants, harsh winters. Best fit for you: "
                      "Logan Square.",
           "question": "Keep Chicago on the shortlist?"},
    ]},
]
TURNS_PER_AGENT = len(AGENTS[0]["turns"])
assert all(len(a["turns"]) == TURNS_PER_AGENT for a in AGENTS)


def tokens(text: str) -> int:
    return max(1, round(len(text) / CHARS_PER_TOKEN))


def build_turn(agent: dict, idx: int, last_reply: str | None) -> dict:
    """The turn's pieces in order, each with its token count (0 for tool waits) and fixed seconds.

    Pieces: {"kind": "think" | "call" | "result" | "message", "text", "tokens", "fixed_s"}.
    A "result" piece is the tool's wait: 0 tokens, `fixed_s` seconds, then its text appears.
    """
    turn = agent["turns"][idx]
    pieces = []
    for i, step in enumerate(turn["steps"]):
        if step[0] == "think":
            text = step[1]
            if i == 0 and idx > 0 and last_reply:
                quote = last_reply.strip().replace("\n", " ")
                quote = quote if len(quote) <= 60 else quote[:57].rstrip() + "..."
                text = f'They said "{quote}". ' + text
            pieces.append({"kind": "think", "text": text, "tokens": tokens(text), "fixed_s": 0.0})
        elif step[0] == "write":
            pieces.append({"kind": "write", "text": step[1], "tokens": int(step[2]), "fixed_s": 0.0})
        else:
            _, call, latency, result = step
            pieces.append({"kind": "call", "text": call, "tokens": tokens(call), "fixed_s": 0.0})
            pieces.append({"kind": "result", "text": result, "tokens": 0, "fixed_s": float(latency)})
    msg = f'{turn["message"]} {turn["question"]}'
    pieces.append({"kind": "message", "text": msg, "tokens": tokens(msg), "fixed_s": 0.0})
    return {"pieces": pieces, "message": turn["message"], "question": turn["question"],
            "tokens": sum(p["tokens"] for p in pieces), "fixed_s": sum(p["fixed_s"] for p in pieces),
            "final": idx == len(agent["turns"]) - 1}
