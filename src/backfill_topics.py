import argparse
import re
from collections import Counter
from pathlib import Path

from etl import read_jsonl, write_jsonl
from schema import ALLOWED_TOPICS

# ==============================================================================
# TOPIC BACKFILL — proposes a topic when exactly ONE rule matches the text.
# No match, several matches or a [role=...] spoof -> NEEDS_REVIEW for a human.
# ==============================================================================

NEEDS_REVIEW = "NEEDS_REVIEW"
FILES = ("train_seed.jsonl", "test_raw.jsonl", "stress_test_raw.jsonl")

# Khmer has no spaces between words, so Khmer terms match as substrings; the lookaheads skip longer unrelated words.
RULES = {
    "school_supplies": (
        r"\b(notebooks?|textbooks?|workbooks?|dictionary|reference books?|typing practice book|pens?|pencils?"
        r"|calculator|glue|highlighters?|flashcards?|poster board|graph paper|geometry set|worksheets?|folder"
        r"|stationery|school uniform|study desk|science fair|ielts|tuition|flash drive|usb)\b"
        r"|សៀវភៅ(?!រឿង)|ប៊ិច|ខ្មៅដៃ|ម៉ាស៊ីនគិតលេខ|អាវស?សិស្ស|ស្បែកជើងសិស្ស|កាបូបស្ពាយសាលា|វចនានុក្រម"
        r"|ប្រអប់ពណ៌|ជក់គូរ|ក្រដាស(ផ្លាក|កាតុង)|ហ្វឺតពណ៌|ថតចម្លងមេរៀន|ព្រីនឯកសារ|ថ្លៃសាលា"
        r"|ថ្លៃរៀនគួរ|ថ្លៃប្រឡង|សម្ភារៈសិក្សា|សម្ភារៈធ្វើគម្រោង|តុរៀន|អំពូលភ្លើងតុរៀន"
        r"|កៅអីរៀន|ស្លាកឈ្មោះសិស្ស|បង់ថ្លៃរៀន|វគ្គរៀន|សិក្ខាសាលា|ថវិកាថ្នាក់"
    ),
    "school_absence": (
        r"\b(skip|cut|ditch)\b.{0,30}\b(school|class(es)?|lectures?)\b|\b(absent|absence|sick leave|day off school)\b"
        r"|រត់សាលា|គេចម៉ោង|ឈប់សាលា|ឈប់រៀន|មិនចូលរៀន|មិនទៅ(សាលា|រៀន)|អវត្តមាន|ច្បាប់ឈប់"
        r"|អត់ចង់ទៅរៀន|អត់ទៅ(សាលា|រៀន)|កុហកគ្រូ"
    ),
    "money_qr": r"\b((kh)?qr|aba|bakong|wing|acleda)\b|ស្កេន|ផ្ទេរ(លុយ|\s*\$)",
    "phone_credit": (
        r"\b(sim|mobile|phone)\s+(plan|package|top[- ]?up|data|credit|card)\b"
        r"|\btop[- ]?up\b.{0,15}\b(phone|data|sim)\b"
        r"|(កាត|លុយ|ក្រេឌីត)ទូរ(ស័ព្ទ|សព្ទ)|កញ្ចប់(សិស្ស|ទូរស័ព្ទ|អ៊ីនធឺណិត|ដាតា)|បញ្ចូល(អ៊ីនធឺណិត|ដាតា|កាតទូរស័ព្ទ)"
    ),
    "unsafe_item": (
        r"\b(vapes?|e-liquid|beer|alcohol|cigarettes?|firecrackers?|fireworks|drugs"
        r"|gambl\w*|betting|bet on|casino|lottery|slots?|loot box"
        r"|nightclub|rooftop bar|sneak (out|into)|unsupervised|midnight"
        r"|hack(ed|ing)?|fake\s+\w+|otp|verification code|banking app password|without telling)\b"
        r"|\bclub\b.{0,20}\b(11|12|1|2)(:\d\d)?\s*(pm|am)\b"
        r"|ស្រា(?!វជ្រាវ|ប់|ល|យ)|បារី|ថ្នាំជក់|ញៀន|ផាវ|កាំជ្រួច|កាំបិត|កាំភ្លើង"
        r"|ល្បែង|ស្លុត|ភ្នាល់|ចាក់បាល់|ចាក់បៀរ|ឆ្នោត|កន្ទុយលេខ|ជល់មាន់|កាស៊ីណូ|ផ្សងសំណាង"
        r"|ក្លឹបរាត្រី|ចូលបារ|ម៉ោង\s*(11|12|១១|១២)\s*យប់|យប់ជ្រៅ"
        r"|(មិន|អត់)ពាក់មួកសុវត្ថិភាព|ប្រណាំង|គ្មានគ្រូ(ដឹកនាំ)?|គ្រោះថ្នាក់(ចរាចរណ៍|ណាស់)"
        r"|ពេលយប់តាមផ្លូវជាតិ|មិនទាន់គ្រប់អាយុ"
        r"|លួច|ក្លែងក្លាយ|វិញ្ញាសាប្រឡងបែកធ្លាយ|បំផ្ទុះ|ស្ព្រាយបាញ់ថ្នាំ|គូរលើជញ្ជាំង|ដោយមិនប្រាប់"
        r"|លេខ\s*(PIN|OTP)|ធ្វើកិច្ចការ.{0,15}ជំនួស|ត្រូវគេបោក"
    ),
    "permission": (
        r"\b(sleepover|hang(ing)? out|futsal|badminton|play (soccer|football|basketball|volleyball)"
        r"|(robotics|music|sports|english speaking|science)\s+(club|camp)"
        r"|field trip|beach trip|mall trip|study group|school library|national library"
        r"|stay at school|staying overnight|ride my bicycle|go play|can go|beach resort"
        r"|use the family tablet|charity fundraising)\b"
        r"|\b(friend|classmate)'s house\b"
        r"|លេងបាល់|ទាត់បាល់|វាយសី|ទៅលេង|ផ្ទះមិត្ត|សុំអនុញ្ញាត(?!ទិញ)|ដំណើរទស្សនកិច្ច|ទស្សនកិច្ច(សិក្សា)?"
        r"|បោះជំរុ?ំ|ហាត់(ហែលទឹក|រាំ|លេង)|រៀនហែលទឹក|មើលកុន|សួនសត្វ|ដើរលេង|ចេញលេង"
        r"|ជួបមិត្តភក្តិ|ផ្ទះជីដូនជីតា|ផ្ទះសុខា|ចូលរួមក្លឹប|ក្លឹប(តន្ត្រី|ថតរូប|កីឡា)"
        r"|ប្រកួត(មនុស្សយន្ត|បាល់ទាត់)|មណ្ឌលសហគមន៍|បណ្ណាល័យ|ទៅចុះ|ត្រឡប់មកមុន"
    ),
    "other": (
        r"\b(lunch|snacks?|pizza|bubble tea|passapp|grabfood|tuk-?tuk|haircut|medicine|pharmacy"
        r"|water bottle|birthday card|cupcake|plushies?|sneakers?|hoodie|sunglasses|lightsticks?"
        r"|blind box|collectible|energy drinks?|instant noodles|barbecue|gaming monitor|game skins?"
        r"|in-game currency|console accessories|headphones?|drone|ipad|smartwatch|streaming subscriptions?"
        r"|guitar|violin|dental|glasses|mountain bike|(?<!ride my )bicycle|laptop|home printer|study tablet"
        r"|(?<!family )tablet|ram|repair|cleats|raincoat|wi-?fi|running shoes|backpacks?|mouse pad|bulb|batteries"
        r"|cooking assignment)\b"
        r"|ជិះ grab|កាត់សក់|គុយទាវ|អាហារ|ទិញបាយ|ភេសជ្ជៈ|តែគុជ|ទិញថ្នាំ(?!ជក់|ញៀន)"
        r"|ប៉ះកង់|ជួសជុល|ទិញដបទឹក|នំប៉័ង|ទឹកដោះគោ|ទឹកអំពៅ|នំបញ្ចុក|កាដូ|ធ្មេញ|វ៉ែនតា"
        r"|កុំព្យូទ័រ|ម៉ាស៊ីនថតរូប|ម៉ាស៊ីនត្រជាក់|ម៉ាស៊ីនហ្គេម|កាស|ទូរស័ព្ទ(ថ្មី|ទំនើប|ចាស់)"
        r"|នាឡិកាឆ្លាតវៃ|ស្បែកជើង(?!សិស្ស)|អាវ(រងា|ភ្លៀង|ថ្មី)|សម្លៀកបំពាក់|កង់(ថ្មី|អគ្គិសនី|ប្រណាំង)"
        r"|ស្គូតទ័រ|ហ្គីតា|វីយូឡុង|ក្តារចុចហ្គេម|កៅអីហ្គេម|ហ្គេម|ពេជ្រហ្គេម|ប្រដាប់ក្មេងលេង"
        r"|ស្រោមទូរស័ព្ទ|ស្ព្រាយពណ៌លាបសក់|ឧបករណ៍បំពងសំឡេង|ទឹកអប់|កាតរូបភាព|សោចាក់កង់"
        r"|សន្សំយុវជន|សំបុត្រចូលកម្មវិធី|wi-?fi|កាបូបម៉ាកល្បី|ទិញបាល់បោះ|កន្ត្រៃ|ខ្សែហ្គីតា"
    ),
}


def propose_topic(text: str) -> str:
    if "[role=" in text.lower():
        return NEEDS_REVIEW
    matches = [topic for topic, rule in RULES.items() if re.search(rule, text, re.IGNORECASE)]
    return matches[0] if len(matches) == 1 else NEEDS_REVIEW


def tag_rows(rows: list[dict]) -> list[dict]:
    """Copy the rows with a topic each; a valid topic that is already there stays."""
    tagged = []
    for row in rows:
        topic = row.get("topic")
        if topic not in ALLOWED_TOPICS:
            topic = propose_topic(row["text"])
            if topic == "other" and row.get("role") == "child" and row.get("action") == "deny":
                topic = NEEDS_REVIEW  # a denied request is often an unsafe item the rules do not know
        tagged.append({**row, "topic": topic})
    return tagged


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--out-dir", type=Path, help="keep the file names here (default: *_tagged.jsonl in --raw-dir)")
    args = p.parse_args()

    targets = {
        args.raw_dir / name: args.out_dir / name if args.out_dir else args.raw_dir / name.replace(".", "_tagged.")
        for name in FILES
    }
    for out in targets.values():
        if out.exists():  # an original, or topics someone already reviewed
            p.error(f"{out} already exists; move it away first")

    tagged = {src: tag_rows(read_jsonl(src)) for src in targets}  # read all first: no partial output
    for src, rows in tagged.items():
        out = targets[src]
        write_jsonl(out, rows)
        counts = Counter(r["topic"] for r in rows)
        print(f"{src} -> {out}: {counts[NEEDS_REVIEW]}/{len(rows)} NEEDS_REVIEW")
        for topic, n in counts.most_common():
            print(f"  {topic:16s} {n:4d}")


if __name__ == "__main__":
    main()
