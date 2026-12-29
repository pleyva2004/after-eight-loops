"""40 IOI template families, five matched pairs each, plus deterministic name assignment.

Template slots: {A} first-mentioned name, {B} second-mentioned name, {S} repeated subject
(A or B); every other slot is a content word with one filler per pair.
"""
from typing import Dict, List, Tuple


def fam(template: str, keys: str, *rows: str) -> dict:
    """keys and rows are '|'-separated; one row per pair."""
    names = keys.split("|")
    fillers = [dict(zip(names, row.split("|"), strict=True)) for row in rows]
    assert len(fillers) == 5, template
    return {"template": template, "fillers": fillers}


FAMILIES: List[dict] = [
    # F01
    fam("When {A} and {B} went to the {place}, {S} gave {obj} to", "place|obj",
        "store|a drink", "market|a basket", "bakery|a cookie", "pharmacy|a receipt", "museum|a map"),
    # F02
    fam("After {A} and {B} finished {activity}, {S} handed the {obj} to", "activity|obj",
        "washing the dishes|towel", "painting the fence|brush", "their workout|water bottle",
        "counting the stock|clipboard", "cleaning the car|keys"),
    # F03
    fam("{A} and {B} were working in the {place}. Then {S} passed the {obj} to", "place|obj",
        "garden|shovel", "kitchen|salt", "garage|wrench", "laboratory|notebook", "workshop|hammer"),
    # F04
    fam("While {A} and {B} waited at the {place}, {S} sent {obj} to", "place|obj",
        "airport|a text message", "clinic|a funny picture", "bus stop|a link",
        "train station|a short video", "post office|a calendar invite"),
    # F05
    fam("Yesterday {A} and {B} visited the {place}, and {S} offered {obj} to", "place|obj",
        "zoo|a snack", "aquarium|a brochure", "orchard|a ripe apple", "castle|a warm blanket",
        "gallery|a ride home"),
    # F06
    fam("Before {A} and {B} left the {place}, {S} showed the {obj} to", "place|obj",
        "office|holiday photos", "cottage|old photograph", "gym|class schedule",
        "studio|latest sketch", "hotel|tourist map"),
    # F07
    fam("Once {A} and {B} had unpacked the {container}, {S} lent {obj} to", "container|obj",
        "camping gear|a flashlight", "moving boxes|a screwdriver", "suitcases|a phone charger",
        "picnic basket|a pocketknife", "art supplies|a paintbrush"),
    # F08
    fam("As {A} and {B} played in the {place}, {S} threw the {obj} to", "place|obj",
        "park|frisbee", "backyard|tennis ball", "schoolyard|basketball", "pool|beach ball",
        "meadow|football"),
    # F09
    fam("In the {place}, {A} and {B} found {obj}. Later that night, {S} read it aloud to", "place|obj",
        "attic|an old diary", "library|a book of fairy tales", "cellar|a faded letter",
        "storeroom|a collection of poems", "basement|a dusty yearbook"),
    # F10
    fam("Because {A} and {B} were both {state}, {S} brought {obj} over to", "state|obj",
        "feeling ill|a bowl of soup", "shivering|a thick sweater", "hungry|a sandwich",
        "exhausted|a strong coffee", "bored|a jigsaw puzzle"),
    # F11
    fam("Last {time}, {A} and {B} took a trip to {dest}. Afterwards, {S} mailed {obj} to",
        "time|dest|obj",
        "summer|the coast|a postcard", "winter|the mountains|a framed photo",
        "spring|the capital|a souvenir", "week|the desert|a small package",
        "autumn|the lakes|a thank-you card"),
    # F12
    fam("{A} met {B} at the {place}, and soon {S} was telling {obj} to", "place|obj",
        "fairground|a long story", "bookshop|a ghost story", "courthouse|a strange joke",
        "farmers market|an exciting tale", "laundromat|a family legend"),
    # F13
    fam("{A} and {B} have been rehearsing all {time}, and now {S} has just handed the {obj} to",
        "time|obj",
        "morning|script", "afternoon|microphone", "evening|sheet music", "weekend|violin",
        "week|costume"),
    # F14
    fam("Since {A} and {B} both enjoy {hobby}, {S} recommended {obj} to", "hobby|obj",
        "mysteries|a new novel", "jazz|a rare record", "hiking|a trail guide",
        "cooking|a recipe book", "films|a long documentary"),
    # F15
    fam("The day {A} and {B} moved into the new {place}, {S} gave a spare {obj} to", "place|obj",
        "apartment|key", "office|monitor", "dormitory|pillow", "house|garage opener",
        "warehouse|badge"),
    # F16
    fam("During the {event}, {A} and {B} sat side by side. At one point {S} whispered {obj} to",
        "event|obj",
        "lecture|a question", "movie|a warning", "ceremony|a joke", "meeting|a reminder",
        "concert|a quick comment"),
    # F17
    fam("{A} and {B} were packing for the {trip} when {S} tossed {obj} to", "trip|obj",
        "camping trip|a rolled-up sleeping bag", "beach holiday|a bottle of sunscreen",
        "ski weekend|a pair of gloves", "fishing trip|a floppy hat", "road trip|a folded map"),
    # F18
    fam("Tomorrow {A} and {B} will meet at the {place}, where {S} will deliver the {obj} to",
        "place|obj",
        "library|lecture notes", "depot|heavy parcel", "cafe|signed contract",
        "harbor|spare anchor", "theater|opening night tickets"),
    # F19
    fam("If {A} and {B} ever get to {dest}, {S} has promised to show the {sight} to", "dest|sight",
        "Rome|ancient ruins", "the island|old lighthouse", "the canyon|best viewpoint",
        "Tokyo|night markets", "the valley|hidden waterfall"),
    # F20
    fam("To cheer things up while {A} and {B} were stuck at the {place}, {S} sang {obj} to",
        "place|obj",
        "station|a silly song", "cabin|an old lullaby", "office|a show tune", "airport|a folk song",
        "campsite|a cheerful ballad"),
    # F21
    fam("After a long {shift}, {A} and {B} sat down in the {room}. {S} made a cup of {drink} and gave it to",
        "shift|room|drink",
        "shift|break room|tea", "day|living room|cocoa", "drive|diner|coffee",
        "rehearsal|lounge|cider", "class|cafeteria|hot chocolate"),
    # F22
    fam("With the {event} only a day away, {A} and {B} divided the chores, and {S} emailed the {doc} to",
        "event|doc",
        "party|guest list", "conference|agenda", "yard sale|price sheet", "trip|itinerary",
        "recital|program"),
    # F23
    fam("Every morning {A} and {B} share a {ride}, and every morning {S} hands the {obj} to", "ride|obj",
        "taxi|newspaper", "carpool|parking pass", "ferry|thermos", "train|crossword puzzle",
        "van|gate card"),
    # F24
    fam("Although {A} and {B} had argued about the {topic}, {S} later wrote an apology to", "topic|x",
        "budget|", "seating plan|", "thermostat|", "paint color|", "travel route|"),
    # F25
    fam("The {weather} caught {A} and {B} halfway up the {place}, so {S} gave a spare {obj} to",
        "weather|place|obj",
        "rain|hill|raincoat", "snow|mountain|scarf", "hail|ridge|helmet", "cold wind|tower|jacket",
        "fog|trail|whistle"),
    # F26
    fam("{A} and {B} were the last two left in the {place}. Before locking up, {S} handed the {obj} to",
        "place|obj",
        "library|keys", "bakery|leftover bread", "museum|master key", "clubhouse|cash box",
        "greenhouse|watering can"),
    # F27
    fam("Just as {A} and {B} reached the {place}, {S} remembered the borrowed {obj} and returned it to",
        "place|obj",
        "trailhead|compass", "theater|scarf", "subway|umbrella", "stadium|lantern",
        "dock|pocket watch"),
    # F28
    fam("{A} and {B} had not seen each other in years. Over {food}, {S} proudly showed {obj} to",
        "food|obj",
        "coffee|a recent painting", "pizza|a running medal", "tea|a family album",
        "noodles|a new tattoo", "pancakes|a published article"),
    # F29
    fam("In the final minute of the {game}, with {A} and {B} on the same team, {S} made a perfect pass to",
        "game|x",
        "soccer match|", "basketball game|", "hockey match|", "rugby match|", "handball game|"),
    # F30
    fam("{A} and {B} sat at opposite ends of the {room}. Quietly, {S} slid a folded note across the table to",
        "room|x",
        "library|", "cafeteria|", "boardroom|", "study hall|", "dining room|"),
    # F31
    fam("When the {machine} broke down, {A} and {B} were both nearby, and {S} patiently explained the repair to",
        "machine|x",
        "printer|", "tractor|", "dishwasher|", "elevator|", "projector|"),
    # F32
    fam("For weeks {A} and {B} had been trading {things}. This morning {S} texted a new one to",
        "things|x",
        "recipes|", "riddles|", "puns|", "playlists|", "crossword clues|"),
    # F33
    fam("Out on the {water}, {A} and {B} took turns {act}. Eventually {S} passed the {obj} back to",
        "water|act|obj",
        "lake|fishing|rod", "river|paddling|oar", "bay|steering|compass",
        "sea|watching for whales|telescope", "pond|sailing a toy boat|remote control"),
    # F34
    fam("{A} and {B} planned to meet at the {place} so that {S} could sell an old {obj} to", "place|obj",
        "flea market|bicycle", "parking lot|guitar", "cafe|camera", "fairground|typewriter",
        "community hall|record player"),
    # F35
    fam("As soon as {A} and {B} got home from the {place}, {S} served a bowl of {food} to", "place|food",
        "pool|soup", "match|chili", "hike|ice cream", "office|ramen", "concert|popcorn"),
    # F36
    fam("{A} and {B} arrived early at the {venue}, but it was already crowded, so {S} saved a seat for",
        "venue|x",
        "theater|", "lecture hall|", "stadium|", "cinema|", "auditorium|"),
    # F37
    fam("It started to pour while {A} and {B} were walking to the {place}, so {S} offered to share an umbrella with",
        "place|x",
        "school|", "bank|", "restaurant|", "gym|", "ferry terminal|"),
    # F38
    fam("{A} and {B} had been neighbors for years, and on {holiday} {S} baked {treat} for", "holiday|treat",
        "Thanksgiving|a pumpkin pie", "New Year's Eve|a honey cake", "Halloween|a tray of muffins",
        "Valentine's Day|a batch of brownies", "Christmas Eve|a loaf of gingerbread"),
    # F39
    fam("Having completed the {project} together, {A} and {B} went out to celebrate, where {S} presented a tiny trophy to",
        "project|x",
        "mural|", "garden shed|", "patchwork quilt|", "model ship|", "escape room|"),
    # F40
    fam("According to the old {record}, {A} and {B} spent one {season} at the {place}, where {S} taught {skill} to",
        "record|season|place|skill",
        "diary|summer|farm|a card trick", "logbook|winter|lighthouse|a chess opening",
        "scrapbook|spring|ranch|a dance step", "journal|autumn|lodge|a sailor's knot",
        "newsletter|July|youth camp|a magic trick"),
]

# Every name below is a single token as " Name" (checked again by build_prompts.py).
# FEMALE_BOTH and all MALE names are also a single token as bare "Name".
FEMALE_BOTH = "Mary Sarah Emma Anna Julia Alice Emily Jane Rachel Maria Carol Mia Kelly Lily".split()
FEMALE_SPACED_ONLY = ("Laura Lisa Kate Lucy Susan Karen Nancy Linda Helen Amy Jessica Jennifer "
                      "Elizabeth Rebecca Hannah Olivia Sophie Claire Amanda Angela Julie Victoria "
                      "Samantha Andrea Monica Martha").split()
MALE = ("John Michael David James Robert Tom Paul Peter Daniel Kevin Brian Jason Andrew Joseph "
        "Thomas George Ryan Jacob Eric Scott Samuel Alexander Jerry Henry Adam Douglas Carl Simon "
        "Alex Sam Ben Leo Oliver Harry Charlie Jake Victor Joe Tim Chris").split()
MAX_PAIRS_PER_NAME = 5


def assign_names() -> Dict[Tuple[int, int], Tuple[str, str]]:
    """Return {(family index, pair index): (A, B)}.

    Each pair is one female and one male name; which gender is mentioned first alternates
    within a family and the starting gender alternates between families. Families whose
    frame opens with a name are filled first, from names that are single tokens both ways.
    """
    female = FEMALE_BOTH + FEMALE_SPACED_ONLY
    use = {n: 0 for n in female + MALE}
    used_pairs = set()
    out: Dict[Tuple[int, int], Tuple[str, str]] = {}
    initial = [f["template"].startswith("{A}") for f in FAMILIES]
    for f in sorted(range(len(FAMILIES)), key=lambda i: not initial[i]):
        pool_f = FEMALE_BOTH if initial[f] else female
        in_family: set = set()
        for k in range(5):
            options = [
                (use[w] + use[m], max(use[w], use[m]), (j - i - f) % len(MALE), i, w, m)
                for i, w in enumerate(pool_f)
                for j, m in enumerate(MALE)
                if w not in in_family and m not in in_family and (w, m) not in used_pairs
                and use[w] < MAX_PAIRS_PER_NAME and use[m] < MAX_PAIRS_PER_NAME
            ]
            *_, w, m = min(options)
            use[w] += 1
            use[m] += 1
            used_pairs.add((w, m))
            in_family |= {w, m}
            out[(f, k)] = (w, m) if (f + k) % 2 == 0 else (m, w)
    return out
