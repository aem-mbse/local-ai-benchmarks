"""Generate tasks-hard.json. Answers are computed here, not typed by hand, so the checks can't drift from the prompts.

Usage: python tools/make_hard_tasks.py   (writes tasks-hard.json next to bench.py)
"""
import datetime
import itertools
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
tasks = []


def add(id_, category, prompt, check, expect):
    tasks.append({'id': id_, 'category': category, 'prompt': prompt, 'check': check, 'expect': expect})


# 1. Constraint puzzle with exactly one solution (verified by brute force below).
def schedule_ok(p):
    return (p['A'] < p['C'] and abs(p['B'] - p['D']) == 1 and p['E'] not in (1, 5)
            and p['C'] == p['E'] + 1 and p['D'] > p['C'] and p['B'] != 5)


sols = [''.join(o) for o in itertools.permutations('ABCDE')
        if schedule_ok({m: i + 1 for i, m in enumerate(o)})]
assert len(sols) == 1, sols
add('schedule-puzzle', 'reasoning',
    'Five meetings A, B, C, D and E fill time slots 1 to 5, one per slot. Rules: A is before C. B and D are in '
    'adjacent slots. E is not in slot 1 or slot 5. C is immediately after E. D is after C. B is not in slot 5. '
    'Give the order from slot 1 to slot 5 as five letters with no spaces on the last line.',
    'regex', rf'{sols[0]}\W*$')

# 2. Counting.
pins = sum(1 for x in itertools.product(range(10), repeat=4) if sum(x) == 10)
add('count-pins', 'math',
    'How many 4-digit PINs from 0000 to 9999 have digits that add up to exactly 10? Give the number alone on the '
    'last line.', 'regex', rf'(^|\D){pins}\W*$')

# 3. Letter counting (hard for tokenized models).
sentence = 'Several seasoned engineers reviewed the seven revised sensor schemes every evening.'
add('count-letters', 'reasoning',
    f'How many times does the letter "e" (lowercase or uppercase) appear in this sentence?\n\n{sentence}\n\n'
    'Give the number alone on the last line.', 'regex', rf'(^|\D){sentence.lower().count("e")}\W*$')

# 4. Business-day arithmetic with a holiday.
d, n, holiday = datetime.date(2027, 1, 25), 0, datetime.date(2027, 2, 15)
while True:
    if d.weekday() < 5 and d != holiday:
        n += 1
        if n == 17:
            break
    d += datetime.timedelta(days=1)
add('business-days', 'reasoning',
    'A task starts on Monday 2027-01-25 and takes 17 business days, counting the start day as day 1. Business days '
    'are Monday to Friday, except that 2027-02-15 is a holiday. On what date is the last day of work? Give the date '
    'as YYYY-MM-DD on the last line.', 'regex', rf'{d.isoformat()}\W*$')

# 5. Table aggregation.
random.seed(7)
regions = ['North', 'South', 'East', 'West']
lines, totals = ['order_id,region,qty,unit_price'], {r: 0.0 for r in regions}
for i in range(1, 25):
    r, q, p = random.choice(regions), random.randint(1, 20), random.choice([4.5, 7.25, 12.0, 19.99, 3.1])
    lines.append(f'{1000 + i},{r},{q},{p}')
    totals[r] += q * p
best = max(totals, key=totals.get)
add('table-aggregate', 'data',
    'Revenue is qty times unit_price. Which region has the highest total revenue in this CSV, and what is that '
    'total rounded to 2 decimals? Reply with JSON only: {"region": ..., "revenue": ...} where revenue is a number.'
    '\n\n' + '\n'.join(lines),
    'answer_python',
    f"import json,re\nm=re.search(r'\\{{.*\\}}',answer,re.S)\nobj=json.loads(m.group(0))\n"
    f"assert obj['region']=={best!r}\nassert abs(float(obj['revenue'])-{round(totals[best], 2)})<0.01")

# 6. Requirements traceability.
reqs = {f'R{i}': None for i in range(1, 11)}
tests = {'T1': ['R1', 'R2'], 'T2': ['R2', 'R5'], 'T3': ['R7'], 'T4': ['R1', 'R9'], 'T5': ['R5', 'R10']}
covered = {r for rs in tests.values() for r in rs}
untested = sorted((r for r in reqs if r not in covered), key=lambda r: int(r[1:]))
table = '\n'.join(f'{t}: verifies {", ".join(rs)}' for t, rs in tests.items())
add('traceability-gaps', 'systems',
    f'A spec has requirements R1 through R10. These tests exist:\n{table}\n\nWhich requirements have no test? Reply '
    'with JSON only: {"untested": [...]} listing the IDs as strings in numeric order.',
    'json_keys', {'untested': untested})

# 7. Long context with a later correction (needle in a haystack, with distractors).
random.seed(11)
pumps = [f'P-{i}' for i in range(1, 13)]
codes = {p: ''.join(random.choice('ABCDEFGHJKLMNPQRSTUVWXYZ23456789') for _ in range(4)) for p in pumps}
new_p7 = 'Z7R2'
log = []
for day in range(1, 41):
    p = random.choice(pumps)
    log.append(f'Day {day}: routine inspection of {p}; vibration {random.randint(2, 9)} mm/s, temperature '
               f'{random.randint(40, 75)} C, no action. Operators noted normal flow on lines {random.randint(1, 9)} '
               f'and {random.randint(10, 19)}.')
    if day == 6:
        log.append('Day 6: maintenance codes issued: ' + '; '.join(f'{p} = {c}' for p, c in codes.items()) + '.')
    if day == 29:
        log.append(f'Day 29: after the controller swap, the maintenance code for P-7 was reissued as {new_p7}. Other '
                   'codes are unchanged.')
    if day == 33:
        log.append(f'Day 33: reminder that the maintenance code for P-8 is {codes["P-8"]}.')
add('long-context-update', 'long-context',
    'Read this maintenance log.\n\n' + '\n'.join(log) + '\n\nWhat is the current maintenance code for pump P-7? '
    'Give only the code on the last line.', 'regex', rf'{new_p7}\W*$')

# 8. Code: parser with error handling.
add('code-parse-duration', 'coding',
    'Write a Python function parse_duration(s) that converts strings like "1h30m", "45s", "2d4h" or "1h0m15s" into '
    'a total number of seconds (int). Units are d, h, m, s, each used at most once, in that order. Raise ValueError '
    'for an empty string, unknown units, a unit without a number, repeated or out-of-order units. Reply with one '
    'python code block only.',
    'python',
    "assert parse_duration('1h30m')==5400\nassert parse_duration('45s')==45\nassert parse_duration('2d4h')==187200\n"
    "assert parse_duration('1h0m15s')==3615\n"
    "for bad in ['', '5x', 'h', '1m1h', '1h1h', '1.5h']:\n"
    "    try:\n        parse_duration(bad)\n    except ValueError:\n        pass\n"
    "    else:\n        raise AssertionError(bad)")

# 9. Code: deterministic topological sort with cycle detection.
add('code-topo-order', 'coding',
    'Write a Python function build_order(deps) where deps maps each task name to a list of tasks it depends on. '
    'Tasks that appear only as dependencies are tasks too. Return a list of all tasks in an order where every task '
    'comes after its dependencies; when several tasks are ready at once, pick the alphabetically smallest first. '
    'Raise ValueError if there is a cycle. Reply with one python code block only.',
    'python',
    "assert build_order({'b':['a'],'c':['a'],'d':['b','c']})==['a','b','c','d']\n"
    "assert build_order({'z':[],'y':['x']})==['x','y','z']\nassert build_order({})==[]\n"
    "try:\n    build_order({'a':['b'],'b':['a']})\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('cycle')")

# 10. Bug fix.
add('code-fix-bug', 'coding',
    'This function should return the index of target in the sorted list xs, or -1 if absent, but it has bugs. '
    'Return a corrected version with the same name and signature. Reply with one python code block only.\n\n'
    '```python\ndef find(xs, target):\n    lo, hi = 0, len(xs)\n    while lo < hi:\n        mid = (lo + hi) // 2\n'
    '        if xs[mid] < target:\n            lo = mid\n        elif xs[mid] > target:\n            hi = mid - 1\n'
    '        else:\n            return mid\n    return -1\n```',
    'python',
    "import random\nfor n in range(0, 30):\n    xs=list(range(0, 2*n, 2))\n    for t in range(-1, 2*n+1):\n"
    "        r=find(xs,t)\n        assert (r==-1 and t not in xs) or (r>=0 and xs[r]==t), (xs,t,r)")

# 11. Multi-constraint writing.
add('constrained-writing', 'instructions',
    'Write exactly three sentences about a lighthouse. The second sentence must contain the word "amber". No word '
    'may contain the letter "z". Use fewer than 60 words in total. Output only the three sentences.',
    'answer_python',
    "import re\nt=answer.strip()\nsents=[s for s in re.split(r'(?<=[.!?])\\s+',t) if s.strip()]\n"
    "assert len(sents)==3, len(sents)\nassert re.search(r'\\bamber\\b',sents[1],re.I)\n"
    "assert 'z' not in t.lower()\nassert len(t.split())<60")

# 12. Exact instruction + format: unit conversion chain.
add('unit-chain', 'math',
    'A tank holds 2.5 cubic meters. It drains at 18 liters per minute for the first 40 minutes, then at 25 liters '
    'per minute until empty. How many minutes does it take to empty in total? Give the number rounded to 1 decimal '
    'on the last line.', 'regex', r'(^|[^\d.])' + re.escape(str(round(40 + (2500 - 18 * 40) / 25, 1))) + r'\W*$')

(ROOT / 'tasks-hard.json').write_text(json.dumps(tasks, indent=2), encoding='utf-8')
print(f'wrote {len(tasks)} tasks to tasks-hard.json')
