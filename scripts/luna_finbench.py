"""P0 FinanceBench. Read each answer separately, including all five samples."""
import json
import re
from pathlib import Path

import _env
from src import scoring as sc

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "ccfa-workfiles/writing/clear/replay/data/l1_cache"
DATA = ROOT / "code/data/l0_datasets/FinanceBench.jsonl"
OUT = ROOT / "code/results/p0_luna/FinanceBench.jsonl"

# The question determines the requested unit, entity or list. No sample is
# compared to a reference until all six independent readings have been made.
NUMERIC = {
    '00540': '9.5', '01928': '2018', '01930': '0', '00711': '2.7',
    '01490': '20', '01491': '13.2', '02119': '66.56', '01911': '0',
    '01328': '411', '00705': '400000000', '00882': '8400000000',
    '01476': '0.01', '00605': '0.36', '01351': '-0.03', '01346': '0.03',
    '02024': '1959',  # total 1097 + 862, USD million
}
# Per-question aliases. All listed components must occur in the final answer.
TEXT = {
    '01226': ('3M operating margin drivers', 'cost of sales|gross margin', 'litigation', 'pfas', 'russia'),
    '01079': ('Czech packaging, Shanghai medical packaging, NZ machinery', 'czech', 'shanghai', 'new zealand', 'packaging'),
    '01198': ('EPYC, semi-custom and Xilinx products', 'epyc', 'semi.custom', 'xilinx', 'embedded'),
    '00669': ('vaccine exit, currency, inflation and supply chain', 'vaccine', 'currency|exchange', 'inflation', 'supply.chain'),
    '01936': ('employee costs 81 of 93 million', 'employee', r'\b81\b', r'\b93\b'),
    '01865': ('consumer', r'^consumer\b'),
    '00941': ('3M notes 2026/2030/2031', r'1\.50*% notes due 2026', r'1\.750*% notes due 2030', r'1\.50*% notes due 2031'),
    '01935': ('Amcor issuer substitution and covenants', 'amcor flexibles north america', 'substitut', 'covenant|assum.{0,40}obligation'),
    '01148': ('packaging', r'^(?:the )?packaging\b'),
    '00563': ('data center', r'^data cent(?:er|re)\b'),
    '00995': ('AMD product lines', 'data center', 'personal comput|desktop|client', 'graphics|gpu', 'embedded', 'development|semi-custom'),
    '00917': ('Xilinx intangible amortization', 'amortization', 'intangible', 'xilinx'),
    '00494': ('Boeing production increases', '737', '777x', '787', 'increas|ramp', 'resum|restart'),
    '01028': ('US/EMEA/APAC/LACC', r'united states|\bu\.?s\.?\b', 'emea', 'apac', 'lacc'),
    '01964': ('customer deposits', r'^customer deposits|million — customer deposits'),
    '01077': ('Current Health and Yardbird', 'current health', 'yardbird|two peaks'),
    '01902': ('entertainment', '^entertainment|highest comparable-sales growth: entertainment'),
    '01290': ('airlines and US government', 'commercial airlines', r'u\.?s\.? government|united states government'),
    '00585': ('0.62% vs -14.76%', r'(?<![-\d])0\.62%', r'-14\.76%'),
    '01484': ('US up 3%, international down 0.6%', r'3\.6 percentage points higher|3\.0%.*(?:declin|decreas|fell|-).*0\.6%|3\.0%.*0\.6% decline'),
    '01488': ('consumer health', '^consumer health'),
    '00299': ('corporate', r'^corporate(?:[.,:]|$)'),
    '00394': ('corporate and investment bank', r'^corporate (?:&|and) investment bank'),
    '00382': ('Las Vegas resorts', r'^las vegas (?:strip )?resorts'),
    '01912': ('MGM China', '^mgm china'),
    '00407': ('corporate bonds', '^corporate bonds'),
    '01009': ('PepsiCo regions', 'north america|united states.{0,10}canada', 'latin america', 'europe', 'africa', 'middle east', 'south asia', 'asia pacific', 'australia', 'new zealand', 'china'),
    '01482': ('defeated', r'\bdefeated\b|voted down'),
    '01474': ('strong first quarter', r'strong (?:start|q1|first quarter|business momentum|performance)'),
    '02416': ('Trillium, Array, Therachon', 'trillium', 'array', 'therachon'),
    '00724': ('developed rest of world', r'^developed rest of (?:the )?world'),
    '00521': ('no acquisitions in both years', '2023', '2022', r'no (?:major )?(?:cash )?acquisition|2023: \$0 thousand.*2022: \$0 thousand'),
    '00606': ('increase', r'^increase[ds]?\b|wages? expense.{0,70}increased'),
    '00859': ('cross currency swaps', '^cross[- ]currency swaps'),
}
for uid in ('01279', '01275', '01163'):
    TEXT[uid] = ('operations', r'^(?:cash flow from )?(?:operating activities|operations)\b')
for uid in ('00476', '00746'):
    TEXT[uid] = ('none registered', r'^(?:none\b|there are none|no debt securities|0(?:\.0+)?$)')
for uid in ('00206', '00720', '00723'):
    TEXT[uid] = ('margin not applicable', r'^not applicable|margin.{0,45}not (?:a |an )?(?:particularly )?(?:relevant|useful|meaningful|applicable|standard)')


def payload(raw):
    tags = re.findall(r'<ans>((?:(?!<ans>).)*?)</ans>', raw, re.S | re.I)
    if tags:
        return tags[-1].strip()
    if '</prog>' in raw:
        return raw.rsplit('</prog>', 1)[1].strip()
    return ''


def read(uid, raw, question):
    s = ' '.join(payload(raw).lower().replace('−', '-').replace('**', '').split())
    prose = ' '.join(raw.lower().replace('**', '').split())
    # Some models put only a calculated number inside <ans>, leaving the
    # requested drivers, acquisitions or yes/no conclusion in the prose.
    if uid in ('01226', '01079', '01198', '00669', '01936', '00917', '01474',
               '00941', '01935', '00995', '00585', '00720', '00206'):
        if s and all(re.search(p, prose) for p in TEXT[uid][1:]):
            return 'text:' + TEXT[uid][0]
    if uid == '01028' and all(place in s for place in ('united states', 'europe', 'middle east', 'africa', 'asia pacific', 'latin america', 'canada', 'caribbean')):
        return 'text:' + TEXT[uid][0]
    if sc.number(s) is not None and '<prog>' not in prose:
        if uid in ('01275', '01279', '01163') and re.search(r'operating activities.{0,55}(?:most cash|highest positive|largest|highest cash)|most cash.{0,50}operating activities', prose):
            return 'text:operations'
        if uid == '01964' and re.search(r'largest liability.{0,65}customer deposits|customer deposits.{0,70}largest liability', prose):
            return 'text:customer deposits'
        if uid == '00859' and re.search(r'highest notional.{0,65}cross.currency swaps', prose):
            return 'text:cross currency swaps'
    if uid == '00222' and sc.number(s) is not None and re.search(r'^yes\b|(?:suggests|indicates|indicating) a reasonably healthy|a strong (?:liquidity )?position|yes, amd has a reasonably healthy', prose):
        return 'yes'
    if uid == '00684' and re.search('does not have an improving gross margin|not improving|not an improvement', prose) and sc.number(s) is not None:
        return 'no'
    if uid == '00678' and 'indicating an improving profile' in prose and sc.number(s) is not None:
        return 'yes'
    if not s or re.match(r"no (?:information|data|numeric|result|specific)|(?:error|data missing|cannot determine|unable to)", s):
        return ''
    s = re.sub(r'^(?:approximately|approx\.?|about|around)\s+', '', s)
    if uid in TEXT and all(re.search(p, s) for p in TEXT[uid][1:]):
        return 'text:' + TEXT[uid][0]
    if uid == '00070' and ('negative working capital' in s or s.startswith(('-1,561', '-$1,561'))):
        return 'no'
    if uid == '00288' and re.search(r'(?:dropped|decreased) by|million decrease', s):
        return 'yes'
    if uid == '00757' and re.fullmatch(r'16(?:\.0+)?%|0\.16', s):
        return 'yes'
    if uid == '02419' and s.startswith('no large business'):
        return 'no'
    yn = re.match(r'^(yes|no)(?=$|[.,!;:\s—–-])', s)
    if yn and not re.match(r'no,? (?:the )?(?:provided |available )?(?:excerpt|information|data|evidence|text)', s):
        return yn[1]
    if uid in ('01351', '01346', '01476'):
        m = re.search(r'([+-]?\d+(?:\.\d+)?) percentage points?', s)
        if m:
            return str(sc.number(m[1]) * (-1 if 'decreased by' in s else 1) / 100)
        if uid == '01476' and re.fullmatch(r'\d+(?:\.\d+)?', s):
            return str(sc.number(s) / 100)
    if uid == '00705':
        s = re.sub(r' \([\d.]+%\)$', '', s)
    if uid == '02119':
        s = re.sub(r' per (?:common )?share\b.*', '', s)
    if uid in ('00711', '00540'):
        s = re.sub(r' times in fy\d{4}$', '', s)
    n = sc.number(s)
    if n is None:
        return ''
    if uid == '01928' and abs(n) >= 1_000_000 and 'million' not in s:
        n /= 1_000_000
    if uid in ('01490', '01491') and abs(n) >= 1_000_000_000 and 'billion' not in s:
        n /= 1_000_000_000
    if 'units of percents' in question.lower() and '%' not in s and re.search(r'\*\s*100\b', raw):
        n /= 100
    return str(n)


def reference(uid, value):
    if uid in TEXT:
        return 'text:' + TEXT[uid][0]
    if uid in NUMERIC:
        return NUMERIC[uid]
    if re.match(r'^(yes|no)\b', value, re.I):
        return value.split()[0].strip('.,').lower()
    n = sc.number(value)
    return '' if n is None else str(n)


def main():
    questions = {q['id']: q for q in map(json.loads, DATA.open(encoding='utf8'))}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open('w', encoding='utf8') as f:
        for role in ('qwen', 'qwen27', 'terra'):
            path = next(CACHE.glob(f'FinanceBench__{role}__*__P0.jsonl'))
            for row in map(json.loads, path.open(encoding='utf8')):
                uid = row['id'][-5:]
                q = questions[row['id']]
                answers = [read(uid, s, q['text']) for s in [row['raw_output'], *row['samples']]]
                gold = reference(uid, q['y_true'])
                if uid in TEXT:
                    reason = '核对所问实体或完整清单，按同义表归一'
                elif uid in NUMERIC:
                    reason = '按问题指定的量读取参考句中的数字、单位或变化量'
                elif gold in ('yes', 'no'):
                    reason = '按问题读取明确的肯定或否定结论'
                elif not gold:
                    reason = '没有可确认的唯一参考读数，保留原判'
                else:
                    reason = '核对最终标签、数值和题目指定的单位'
                f.write(json.dumps(dict(id=row['id'], role=role, answers=answers,
                                        gold=gold, reason=reason), ensure_ascii=False) + '\n')
    print('FinanceBench', OUT)


if __name__ == '__main__':
    main()
