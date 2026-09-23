# Shared-Corpus ANDOR Query-Width Sweep

## Overview

This dataset isolates the effect of query width, defined as the number of
accepted values per queried category, while holding the document corpus, query
categories, and test relevance cardinality fixed. It supports controlled
comparison of retrieval models as each category changes from a narrow
disjunction to a broader disjunction.

The artifact and manifest use the historical name "test length sweep."
"Query width" and "test length" refer to the same controlled quantity in this
dataset.

The final dataset is stored at:

```text
results/output_andor/test_length_sweep
```

It contains:

- one shared corpus of 50,000 documents;
- nine paired test suites with target mean widths from 3.5 to 11.5;
- seven paired training suites with target mean widths from 5.5 to 11.5;
- exactly two relevant documents for every test query at every width;
- nested accepted-value sets, so increasing width only adds accepted values;
- the same query identifiers, category skeletons, shopper names, and test
  positive documents across widths.

The dataset was generated with seed 42 by
`datasets/generate_width_sweep.py`. The shared corpus has Secure Hash
Algorithm 256-bit (SHA-256) digest:

```text
78ba441846795ffb99385b9bf183fc7097cd7f809dd1ef7426de47ef4e7fc9dd
```

## Retrieval task

The attribute vocabulary contains 20 categories with 20 possible values per
category. A document can contain multiple values in each of its present
categories. A query selects a set of required categories and specifies a set
of accepted values for each category.

Let \(C_q\) be the categories required by query \(q\), \(A_q(c)\) the accepted
values for category \(c\), and \(V_d(c)\) the values present in document \(d\).
A document is relevant if and only if it overlaps the accepted set in every
queried category:

\[
d \text{ is relevant to } q
\iff
\forall c \in C_q,\quad V_d(c) \cap A_q(c) \ne \varnothing.
\]

This is an AND-of-OR retrieval condition. Categories are combined by AND,
while accepted values within each category are combined by OR.

## Controlled width sweep

For each query skeleton and category, the generator samples one random ordering
of the 20 vocabulary values. The narrowest suite receives an initial prefix of
that ordering. Every subsequent suite adds exactly one more value from the same
ordering:

\[
A_{3.5}(c) \subset A_{4.5}(c) \subset \cdots \subset A_{11.5}(c).
\]

Consequently, the sweep changes only the number of accepted values per
category. It does not change the corpus, query identifiers, queried categories,
or the ordering of previously accepted values.

Test and training suites use separate query skeletons. All test widths share
the same 1,000 test skeletons, while all training widths share the same 800
training skeletons.

## Generation procedure

### 1. Test query skeletons

The generator uses NumPy's `default_rng` pseudorandom number generator. It first
creates 1,000 test query skeletons. Each skeleton selects
7 to 9 distinct categories from the 20-category vocabulary. Counts are sampled
from the maximum-entropy bounded integer distribution on \([7,9]\) with target
mean 8.0.

The realized category-count distribution is:

| Categories per query | Queries |
|---------------------:|--------:|
|                    7 |     305 |
|                    8 |     357 |
|                    9 |     338 |
|            **Total** | **1,000** |

For every selected category, the narrowest accepted-set size is sampled from
the maximum-entropy bounded integer distribution on \([2,6]\) with target mean
3.5. The accepted set is then expanded by one value at every subsequent width,
producing ranges from 2 to 6 at width 3.5 through 10 to 14 at width 11.5.

### 2. Exact document category quotas

The corpus is assigned an exact quota of 10,000 documents at each category
count from 11 through 15. A shuffled quota vector determines the required
category count for each document during construction. This avoids the
selection bias that would arise from generating a large candidate pool and
retaining only documents that satisfy collision constraints.

Within every present category, a document receives 2 to 4 values. Counts are
sampled from the maximum-entropy bounded integer distribution on \([2,4]\)
with target mean 3.0.

### 3. Shared test positives

Two designated positive documents are constructed for each of the 1,000 test
queries. In every queried category, a positive contains at least one value from
the narrowest accepted set. Because all wider accepted sets contain the
narrowest set, the same two documents remain positive at every width.

The satisfying value in each queried category is sampled uniformly from that
category's accepted set. Remaining document categories are filled according to
the document controls.

Each candidate positive is checked against all test queries at the widest
setting. If it accidentally satisfies another query, fixed-length collision
repair replaces values while preserving at least one accepted value in every
queried category and the document's assigned category count. A positive is
accepted only when it satisfies its owner query and no other test query.

### 4. Shared hard negatives

The generator creates near-miss documents that satisfy most queried categories
but fail exactly one, two, or three categories at the widest setting.

| Hard-negative level | Missed categories | Documents |
|--------------------:|------------------:|----------:|
|                   1 |                 1 |    26,780 |
|                   2 |                 2 |     8,000 |
|                   3 |                 3 |     4,000 |
|           **Total** |                   | **38,780** |

Queries with 7 categories receive 24 level-1, 8 level-2, and 4 level-3
documents. Queries with 8 or 9 categories receive 28 level-1, 8 level-2, and
4 level-3 documents.

For a missed category, all document values are selected outside the widest
accepted set. For every matched category, the document retains a witness from
the narrowest accepted set. Collision repair then ensures that the document
does not satisfy any test query. Since the widest accepted sets contain every
narrower set, a document that fails a category at width 11.5 also fails it at
all narrower widths.

### 5. Distractors and corpus completion

After adding 2,000 designated test positives and 38,780 hard negatives, the
generator fills the remaining 9,220 positions with random distractors. Every
distractor is collision-repaired and retained only if it satisfies none of the
widest test queries. The generator required 10,642 distractor attempts to fill
the corpus.

All positive, hard-negative, and distractor collision checks are performed
against the widest test queries. Training queries are generated afterward, and
their relevance is computed on the resulting frozen corpus.

The conceptual construction composition is:

| Construction role | Documents |
|-------------------|----------:|
| Designated test positives | 2,000 |
| Injected hard negatives | 38,780 |
| Random distractors | 9,220 |
| **Total** | **50,000** |

These roles describe how documents were constructed. Serialized corpus records
use the neutral role `document` because relevance is query-dependent.

### 6. Corpus permutation

After construction, all 50,000 documents are randomly permuted. Positive and
hard-negative indices are remapped to the permuted document identifiers. This
prevents construction order from becoming a retrieval signal.

### 7. Training query suites

Training begins at width 5.5. The generator creates 800 training skeletons
using exact category-count quotas:

| Categories per query | Queries |
|---------------------:|--------:|
|                    5 |     267 |
|                    6 |     266 |
|                    7 |     267 |
|            **Total** | **800** |

For each category, the width-5.5 accepted-set size is sampled from the
maximum-entropy bounded integer distribution on \([4,8]\) with target mean
5.5. The same random value ordering is expanded by one value per wider suite,
ending with the range 10 to 14 at width 11.5.

All 800 sampled skeletons are retained without selecting for high or low
relevance density. The generator computes exact corpus relevance for each
width, so the increasing number of training positives is a natural consequence
of widening the accepted sets.

### 8. Text rendering and output records

Documents are serialized with their category-value mapping, flattened
attributes, category and value counts, structured text, natural-language text,
and a deterministic quality score.

Queries are serialized with their constraints, flattened constraints, category
count, positive count, positive document identifiers, deterministic shopper
name, structured text, compact text, six natural-language paraphrases, metadata,
and the field `sign_rank_upper_bound`, defined as twice the positive count plus
one. The canonical `natural_text` field always uses paraphrase template index
0. Its content still changes across widths because the accepted-value sets
change.

The same query identifier and deterministic shopper name are used for every
width of a paired query.

Shopper-name components are read from a user-supplied local corpus and recombined
without changing the paper's query text. See
[Shopper-name provenance](README.md#shopper-name-provenance) for the source and
fingerprint validation.

### 9. Relevance judgments and grades

Relevance judgments are computed directly from the AND-of-OR rule over the
final in-memory corpus. For each relevant document, the number of matched
values beyond the first required match is summed across queried categories and
normalized by the maximum such count for that query. The grading score is 0.7
times this normalized extra-overlap score plus 0.3 times a deterministic
document-quality score. Up to the 20 highest-scoring relevant documents receive
grade 2, and remaining relevant documents receive grade 1.

Every test query has only two relevant documents, so both test positives
receive grade 2. Dense training queries can have more than 20 positives and
therefore contain both grades.

### 10. Written-file validation

Generation first writes to a temporary directory. The validator then reloads
the serialized corpus and queries and verifies that:

- the corpus contains exactly 50,000 unique document identifiers;
- query identifiers are unique within every query file;
- relevance recomputed from the serialized attributes exactly matches the
  tab-separated relevance judgments;
- recomputed relevance exactly matches each query's stored `positive_ids`;
- recomputed counts exactly match each query's stored `num_positives`;
- every test query has exactly two relevant documents.

Only after all checks pass does the generator write `COMPLETE` and atomically
rename the temporary directory to the final output path.

## Corpus statistics

| Statistic | Final value |
|:----------|------------:|
| Documents | 50,000 |
| Categories per document | 11 to 15 |
| Mean categories per document | 13.000 |
| Values per present category | 2 to 4 |
| Mean values per present category | 2.978 |
| Total values per document | 24 to 55 |
| Mean total values per document | 38.710 |

The category-count distribution is exactly balanced:

| Categories per document | Documents |
|------------------------:|----------:|
|                      11 |    10,000 |
|                      12 |    10,000 |
|                      13 |    10,000 |
|                      14 |    10,000 |
|                      15 |    10,000 |
|               **Total** | **50,000** |

## Test-query statistics

Every test suite contains 1,000 paired queries, uses the same corpus and query
skeletons, and has exactly two relevant documents per query.

| Suite | Categories per query | Mean categories | Accepted values per category | Realized mean | Total accepted values per query | Mean total values | Positives per query |
|------:|:---------------------|----------------:|:-----------------------------|--------------:|:--------------------------------|------------------:|:--------------------|
| 3.5 | 7 to 9 | 8.033 | 2 to 6 | 3.506 | 16 to 41 | 28.166 | Exactly 2 |
| 4.5 | 7 to 9 | 8.033 | 3 to 7 | 4.506 | 23 to 50 | 36.199 | Exactly 2 |
| 5.5 | 7 to 9 | 8.033 | 4 to 8 | 5.506 | 30 to 59 | 44.232 | Exactly 2 |
| 6.5 | 7 to 9 | 8.033 | 5 to 9 | 6.506 | 37 to 68 | 52.265 | Exactly 2 |
| 7.5 | 7 to 9 | 8.033 | 6 to 10 | 7.506 | 44 to 77 | 60.298 | Exactly 2 |
| 8.5 | 7 to 9 | 8.033 | 7 to 11 | 8.506 | 51 to 86 | 68.331 | Exactly 2 |
| 9.5 | 7 to 9 | 8.033 | 8 to 12 | 9.506 | 58 to 95 | 76.364 | Exactly 2 |
| 10.5 | 7 to 9 | 8.033 | 9 to 13 | 10.506 | 65 to 104 | 84.397 | Exactly 2 |
| 11.5 | 7 to 9 | 8.033 | 10 to 14 | 11.506 | 72 to 113 | 92.430 | Exactly 2 |

## Training-query statistics

Every training suite contains the same 800 paired query skeletons. Each suite
has exactly 267 queries with 5 categories, 266 with 6 categories, and 267 with
7 categories, giving an exact mean of 6 categories per query.

| Suite | Accepted values per category | Realized mean | Total accepted values per query | Mean total values | Positives per query | Mean positives |
|------:|:-----------------------------|--------------:|:--------------------------------|------------------:|:--------------------|---------------:|
| 5.5 | 4 to 8 | 5.491 | 20 to 49 | 32.945 | 11 to 1,114 | 208.104 |
| 6.5 | 5 to 9 | 6.491 | 25 to 56 | 38.945 | 36 to 1,571 | 378.955 |
| 7.5 | 6 to 10 | 7.491 | 30 to 63 | 44.945 | 95 to 2,028 | 605.574 |
| 8.5 | 7 to 11 | 8.491 | 35 to 70 | 50.945 | 180 to 2,584 | 880.398 |
| 9.5 | 8 to 12 | 9.491 | 40 to 77 | 56.945 | 294 to 3,076 | 1,185.989 |
| 10.5 | 9 to 13 | 10.491 | 45 to 84 | 62.945 | 413 to 3,474 | 1,505.119 |
| 11.5 | 10 to 14 | 11.491 | 50 to 91 | 68.945 | 606 to 3,815 | 1,821.125 |

## Worked examples

The following five examples come from the width-5.5 suite. In each bundle, the
positive, ordinary negative, and hard negative are labeled relative to the test
query. The training query is an independent example from the width-5.5 training
suite and is not used to label the three displayed documents. Matching numeric
suffixes, such as `test_0` and `train_0`, do not indicate a relationship between
the test and training queries.

### Example 1

**Test query `test_0`**

> Olinda Posso is shopping for a product. They are flexible within each requirement, but
> every requirement is mandatory. Color options include black, cream, brown, or purple;
> Material options include denim, polyester, modal, satin, or chiffon; Fit options include
> regular, cropped, tapered, bootcut, or flared; Size range options include medium, petite
> size, plus size, or one size; Sleeve length options include sleeveless, cap sleeve,
> elbow sleeve, detachable sleeve, or one shoulder; Pattern options include striped,
> plaid, floral, animal print, paisley, or houndstooth; Occasion options include office,
> lounge, beach, formal, semi formal, date night, ceremony, or hiking; Season options
> include spring, summer, year round, cold weather, daytime, or rainy day; Target user
> options include men, teens, toddlers, tall user, or seniors. Find products that satisfy
> all of these requirements.

**Training query `train_0`**

> Karyn Jankowski is shopping for a product. They are flexible within each requirement,
> but every requirement is mandatory. Color options include black, lavender, purple, blue,
> or silver; Garment type options include coat, trousers, blazer, jumpsuit, or kurta;
> Material options include nylon, leather, fleece, cashmere, bamboo, or satin; Texture
> options include smooth, crinkled, rugged, glossy, or beaded; Care instruction options
> include dry clean, line dry, delicate cycle, pre shrunk, wash inside out, or low
> maintenance; Style options include vintage, modern, elegant, professional, or glam. Find
> products that satisfy all of these requirements.

**Positive document `d4677` for `test_0`**

This document satisfies the test query in every queried category.

> It features hoodie, jacket, and vest in linen, viscose, canvas, and chiffon and black
> and pink, with striped and animal print and smooth, quilted, structured, and insulated.
> It is intended for seniors and office workers and fits slim, regular, and flared.
> Additional attributes: size range tall size and one size; sleeve length cap sleeve,
> elbow sleeve, and strapless; closure zip front, side zip, and no closure; occasion
> workout, date night, and hiking; season dry weather, daytime, and vacation; price tier
> value, midrange, and luxury; style preppy, rustic, glam, and formal style; accessory
> compatibility cardigan layer, leggings pairing, and formal shoe match.

**Ordinary negative document `d5` for `test_0`**

This document was generated as a random distractor and does not satisfy the test query.

> The item is available in charcoal, green, and gold, made with rayon, fleece, and satin,
> and has waffle, brushed, and embroidered texture. It works well for beach, hiking,
> commute, and resort, especially in hot weather and windy weather or heavy layer and cozy
> conditions. It sits in the luxury, investment, and handcrafted range. Additional
> attributes: garment type jacket and trousers; size range small, xxl, plus size, and
> maternity size; pattern solid, abstract, and herringbone; care instruction machine wash
> and low maintenance; sustainability biodegradable, carbon neutral, plastic free, and
> ethically made; style edgy, romantic, and chic; target user professionals, dancers, and
> party goers.

**Level-1 hard negative document `d2721` for `test_0`**

This document fails the query on occasion because none of its occasion values
are accepted. It matches material, fit, sleeve length, size range, season,
color, target user, and pattern.

> d2721 is a shopping item from brand cedar fashion, moss and mill, and velvet arc. It is
> intended for men, maternity user, tall user, and students and fits high waist, tapered,
> and petite. Additional attributes: color charcoal, cream, and gold; material linen,
> spandex, and chiffon; size range petite size and eu 36; sleeve length sleeveless,
> balloon sleeve, and strapless; pattern floral, houndstooth, and lace pattern; occasion
> casual, school, dinner, and resort; season spring, monsoon, and daytime; accessory
> compatibility blazer layering, cap match, cardigan layer, and leggings pairing.

### Example 2

**Test query `test_1`**

> Wynona Posso is shopping for a product. They are flexible within each requirement, but
> every requirement is mandatory. Texture options include sheer, crinkled, lightweight,
> stretch, insulated, or beaded; Size range options include xs, medium, xl, tall size,
> plus size, or eu 36; Neckline or collar options include crew neck, peter pan collar,
> shawl collar, wrap neck, off shoulder, henley neck, or zip neck; Pattern options include
> solid, ombre, camo, or embroidered pattern; Price tier options include midrange, under
> 100, designer, student friendly, or limited edition; Sustainability options include
> natural dye, biodegradable, upcycled, locally made, durable, or plastic free; Target
> user options include kids, toddlers, petite user, dancers, or office workers. Find
> products that satisfy all of these requirements.

**Training query `train_1`**

> Ninnie Jankowski is shopping for a product. They are flexible within each requirement,
> but every requirement is mandatory. Texture options include pleated, structured,
> stretch, breathable, matte, embroidered, or beaded; Neckline or collar options include
> notch lapel, sweetheart neck, halter neck, or henley neck; Closure options include
> button front, zip front, buckle, or clasp; Pattern options include animal print, camo,
> graphic, or jacquard; Price tier options include budget, under 50, under 100,
> investment, affordable luxury, handcrafted, or imported. Find products that satisfy all
> of these requirements.

**Positive document `d11917` for `test_1`**

This document satisfies the test query in every queried category.

> It is intended for men, kids, athletes, and office workers and fits cropped, bootcut,
> and plus. Additional attributes: color charcoal, beige, and gold; material wool, denim,
> and cashmere; texture quilted, soft, stretch, and beaded; size range xs, xxl, and unisex
> size; sleeve length elbow sleeve and dolman sleeve; neckline or collar collared and
> shawl collar; closure pullover, button front, and lace up; pattern abstract,
> houndstooth, camo, and lace pattern; weather suitability windproof and odor resistant;
> price tier luxury, under 100, limited edition, and imported; sustainability organic,
> biodegradable, and upcycled.

**Ordinary negative document `d7` for `test_1`**

This document was generated as a random distractor and does not satisfy the test query.

> d7 is a shopping item from brand blue ridge and prism attire. Additional attributes:
> color white and burgundy; material linen, denim, modal, and chiffon; texture smooth,
> rugged, heavyweight, and beaded; neckline or collar v neck, collared, and henley neck;
> pattern polka dot, abstract, and ombre; occasion travel and hiking; season festive, cold
> weather, and humid weather; care instruction machine wash, iron low, colorfast, and wash
> inside out; style minimalist, preppy, romantic, and casual style; target user kids,
> maternity user, seniors, and office workers; accessory compatibility blazer layering,
> sneaker match, and watch pairing.

**Level-2 hard negative document `d325` for `test_1`**

This document fails the query on price tier and neckline or collar because none
of its values in those categories are accepted. It matches size range, target
user, texture, sustainability, and pattern.

> The product combines bamboo and spandex and ribbed, brushed, and lightweight. Additional
> attributes: brand blue ridge, northbay style, and riverloom; fit flared and boxy; size
> range xs, small, and tall size; neckline or collar boat neck, collared, sweetheart neck,
> and halter neck; pattern animal print, herringbone, camo, and graphic; occasion office,
> semi formal, hiking, and dinner; weather suitability waterproof, quick dry, snow ready,
> and sun safe; price tier value, luxury, under 25, and investment; sustainability low
> water, natural dye, locally made, and durable; style bohemian, vintage, and casual
> style; target user teens, petite user, and hikers; accessory compatibility cap match and
> sandal match.

### Example 3

**Test query `test_2`**

> Leslie Posso is shopping for a product. They are flexible within each requirement, but
> every requirement is mandatory. Texture options include brushed, soft, rugged, stretch,
> or matte; Size range options include plus size, one size, unisex size, or eu 38;
> Neckline or collar options include turtleneck, collared, wrap neck, off shoulder, or
> polo collar; Season options include monsoon, transitional, evening, or rainy day;
> Weather suitability options include breathable hot, thermal, rain ready, wrinkle
> resistant, stain resistant, or cozy; Care instruction options include machine wash,
> tumble dry low, line dry, pre shrunk, spot clean, easy care, or dry flat; Target user
> options include women, unisex, petite user, or athletes. Find products that satisfy all
> of these requirements.

**Training query `train_2`**

> Dejuan Jankowski is shopping for a product. They are flexible within each requirement,
> but every requirement is mandatory. Color options include black, lavender, purple, or
> blue; Material options include linen, nylon, viscose, spandex, or chiffon; Texture
> options include waffle, brushed, sheer, insulated, or glossy; Size range options include
> xxl, plus size, one size, unisex size, eu 38, or eu 40; Pattern options include striped,
> colorblock, ombre, or embroidered pattern; Sustainability options include organic,
> biodegradable, repairable, plastic free, slow fashion, ethically made, or zero waste;
> Target user options include men, unisex, teens, or toddlers. Find products that satisfy
> all of these requirements.

**Positive document `d13595` for `test_2`**

This document satisfies the test query in every queried category.

> Compatible with travel bag friendly and cardigan layer. Additional attributes: color
> black, navy, charcoal, and green; material linen, rayon, and satin; texture waffle,
> soft, and insulated; size range xs and unisex size; neckline or collar scoop neck, peter
> pan collar, sweetheart neck, and off shoulder; closure pullover and hook eye; pattern
> colorblock and herringbone; season holiday, cold weather, and rainy day; weather
> suitability quick dry, rain ready, stain resistant, and packable; price tier luxury and
> investment; care instruction tumble dry low, pre shrunk, and wash inside out; target
> user maternity user, petite user, plus user, and minimalists.

**Ordinary negative document `d12` for `test_2`**

This document was generated as a random distractor and does not satisfy the test query.

> d12 is a minimalist, preppy, romantic, and rustic cardigan, dress, and tunic from loom
> lab, echo apparel, amber lane, and northbay style. It has a tailored and boxy fit,
> raglan sleeve, puff sleeve, and kimono sleeve, and a notch lapel and zip neck.
> Additional attributes: color blue, teal, orange, and silver; size range petite size and
> eu 42; pattern checked and plaid; occasion wedding, beach, ceremony, and dinner; price
> tier investment and capsule wardrobe; care instruction spot clean, easy care, and quick
> clean; accessory compatibility travel bag friendly and sandal match.

**Level-3 hard negative document `d10042` for `test_2`**

This document fails the query on texture, care instruction, and neckline or
collar because none of its values in those categories are accepted. It matches
season, target user, size range, and weather suitability.

> It belongs to the student friendly and limited edition range and has colorfast, quick
> clean, and wash inside out care requirements. Additional attributes: texture waffle,
> quilted, sheer, and embroidered; size range xl, maternity size, eu 38, and eu 44;
> neckline or collar v neck and zip neck; pattern paisley, herringbone, and lace pattern;
> occasion formal and dinner; season monsoon, humid weather, daytime, and rainy day;
> weather suitability uv protective, rain ready, humid friendly, and packable;
> sustainability plastic free and renewable fiber; target user kids and athletes.

### Example 4

**Test query `test_3`**

> Ula Posso is shopping for a product. They are flexible within each requirement, but
> every requirement is mandatory. Brand options include loom lab, cotton cove, silver
> loom, blue ridge, or moss and mill; Color options include black, charcoal, cream, beige,
> or lavender; Texture options include ribbed, waffle, pleated, or heavyweight; Closure
> options include zip front, snap button, drawstring, side zip, lace up, or no closure;
> Pattern options include checked, floral, animal print, paisley, abstract, ombre, or
> embroidered pattern; Season options include spring, summer, year round, festive, cold
> weather, or back to school; Weather suitability options include water resistant,
> waterproof, windproof, rain ready, humid friendly, stain resistant, or packable;
> Sustainability options include organic, recycled, cruelty free, locally made,
> responsibly sourced, secondhand, or zero waste; Accessory compatibility options include
> backpack friendly, travel bag friendly, cardigan layer, or formal shoe match. Find
> products that satisfy all of these requirements.

**Training query `train_3`**

> Kaydence Jankowski is shopping for a product. They are flexible within each requirement,
> but every requirement is mandatory. Garment type options include hoodie, coat, trousers,
> or leggings; Neckline or collar options include scoop neck, turtleneck, notch lapel,
> hooded, or wrap neck; Season options include holiday, festive, humid weather, dry
> weather, daytime, vacation, or rainy day; Weather suitability options include quick dry,
> humid friendly, wrinkle resistant, odor resistant, or cozy; Style options include
> vintage, elegant, professional, or formal style. Find products that satisfy all of these
> requirements.

**Positive document `d26765` for `test_3`**

This document satisfies the test query in every queried category.

> Care: line dry, wash cold, and spot clean. Sustainability notes: organic and fair trade.
> Compatible with blazer layering, boot match, cardigan layer, and sandal match.
> Additional attributes: brand nova stitch, blue ridge, and northbay style; color
> charcoal, cream, burgundy, and blue; texture ribbed and embroidered; sleeve length three
> quarter sleeve and one shoulder; closure elastic waist, toggle, hidden zip, and side
> zip; pattern floral and colorblock; season cold weather and rainy day; weather
> suitability waterproof and odor resistant; price tier luxury, under 25, capsule
> wardrobe, and imported; style modern, professional, rustic, and artsy.

**Ordinary negative document `d14` for `test_3`**

This document was generated as a random distractor and does not satisfy the test query.

> Care: delicate cycle and bleach free. Sustainability notes: repairable and ethically
> made. Compatible with belt friendly, handbag match, and raincoat layer. Additional
> attributes: brand northbay style and solara studio; garment type blazer and jumpsuit;
> texture quilted, crinkled, and embroidered; fit oversized, boxy, and athletic; size
> range plus size, unisex size, eu 40, and eu 44; sleeve length cap sleeve and rolled
> sleeve; pattern jacquard and lace pattern; weather suitability quick dry, moisture
> wicking, heavy layer, and stain resistant; price tier value, investment, student
> friendly, and handcrafted; target user kids, tall user, athletes, and seniors.

**Level-1 hard negative document `d1244` for `test_3`**

This document fails the query on weather suitability because none of its
weather values are accepted. It matches color, sustainability, brand, closure,
pattern, season, accessory compatibility, and texture.

> Catalog entry d1244: a sweater, kurta, and tunic with black, charcoal, pink, and teal
> tones and leather, fleece, bamboo, and chiffon fabric. Care: hand wash, tumble dry low,
> line dry, and easy care. Sustainability notes: cruelty free and ethically made.
> Compatible with watch pairing, cardigan layer, and denim pairing. Additional attributes:
> brand casa cloth, echo apparel, moss and mill, and velvet arc; texture ribbed,
> structured, and rugged; size range small, xxl, petite size, and junior; closure hidden
> zip and no closure; pattern animal print, paisley, and herringbone; season summer,
> winter, cold weather, and hot weather; weather suitability insulated cold, moisture
> wicking, heavy layer, and snow ready; target user unisex and tall user.

### Example 5

**Test query `test_4`**

> Julia Posso is shopping for a product. They are flexible within each requirement, but
> every requirement is mandatory. Brand options include nova stitch, urban thread, echo
> apparel, amber lane, or prism attire; Fit options include relaxed, low rise, boxy, or
> petite; Neckline or collar options include v neck, boat neck, collared, mandarin collar,
> hooded, or wrap neck; Closure options include snap button, tie front, drawstring,
> velcro, or magnetic closure; Weather suitability options include insulated cold, water
> resistant, moisture wicking, thermal, wrinkle resistant, or sun safe; Sustainability
> options include low water, carbon neutral, locally made, repairable, slow fashion,
> secondhand, or zero waste; Accessory compatibility options include belt friendly,
> sneaker match, raincoat layer, or formal shoe match. Find products that satisfy all of
> these requirements.

**Training query `train_4`**

> Arthur Jankowski is shopping for a product. They are flexible within each requirement,
> but every requirement is mandatory. Garment type options include blouse, hoodie, coat,
> dress, skirt, or jeans; Sleeve length options include short sleeve, elbow sleeve,
> balloon sleeve, detachable sleeve, or one shoulder; Pattern options include abstract,
> colorblock, tie dye, embroidered pattern, or jacquard; Weather suitability options
> include insulated cold, windproof, quick dry, or humid friendly; Sustainability options
> include vegan, natural dye, repairable, durable, or renewable fiber; Style options
> include streetwear, chic, rustic, utilitarian, or casual style. Find products that
> satisfy all of these requirements.

**Positive document `d19448` for `test_4`**

This document satisfies the test query in every queried category.

> Additional attributes: brand urban thread and highland mode; garment type t shirt,
> cardigan, coat, and blazer; material denim, viscose, leather, and suede; fit oversized,
> flared, and petite; neckline or collar crew neck and wrap neck; closure tie front,
> buckle, magnetic closure, and back zip; occasion office, party, and interview; weather
> suitability insulated cold and quick dry; price tier outlet, affordable luxury, and
> designer; sustainability organic, locally made, ethically made, and zero waste; style
> sporty, romantic, and rustic; target user toddlers, seniors, and dancers; accessory
> compatibility belt friendly, sneaker match, jewelry pairing, and formal shoe match.

**Ordinary negative document `d26` for `test_4`**

This document was generated as a random distractor and does not satisfy the test query.

> The product combines nylon and fleece and brushed and lightweight. It has a turtleneck
> and collared, sleeveless, elbow sleeve, dolman sleeve, and adjustable sleeve, and snap
> button, tie front, and double breasted. It belongs to the budget, premium, and
> investment range and has bleach free and wash inside out care requirements. Additional
> attributes: color white, brown, green, and orange; garment type hoodie, jacket, and
> kurta; fit longline and maternity; season holiday and festive winter; weather
> suitability thermal, heavy layer, and cozy; style sporty, preppy, and modern; accessory
> compatibility belt friendly and cardigan layer.

**Level-2 hard negative document `d19248` for `test_4`**

This document fails the query on sustainability and closure because none of its
values in those categories are accepted. It matches neckline or collar, fit,
weather suitability, brand, and accessory compatibility.

> Compatible with blazer layering, sneaker match, gym bag friendly, and coat layer.
> Additional attributes: brand vivid line, echo apparel, and solara studio; texture
> smooth, structured, glossy, and embroidered; fit high waist, athletic, maternity, and
> petite; size range one size, kids, eu 38, and eu 42; sleeve length rolled sleeve and
> detachable sleeve; neckline or collar crew neck, v neck, and mock neck; closure buckle
> and no closure; pattern checked and abstract; weather suitability snow ready and sun
> safe; sustainability recycled, natural dye, biodegradable, and ethically made.


## Directory layout

The root contains the shared corpus, global manifest, and completion marker:

```text
test_length_sweep/
|-- corpus/
|   `-- documents.jsonl
|-- manifest.json
|-- COMPLETE
|-- mean_3_5/
|-- mean_4_5/
|-- mean_5_5/
|-- ...
`-- mean_11_5/
```

Each width contains a test split:

```text
mean_X_5/
|-- manifest.json
`-- test/
    |-- queries.jsonl
    |-- qrels.tsv
    `-- hard_negatives.tsv
```

Widths 5.5 through 11.5 also contain a training split:

```text
mean_X_5/
`-- train/
    |-- queries_train.jsonl
    `-- qrels_train.tsv
```

The corpus and query records use JSON Lines (JSONL). Relevance judgments and
hard-negative metadata use tab-separated values (TSV).

## Reproduction

From the repository root, set `LIMIT_CORPUS` to the local released full LIMIT
corpus JSONL described in [the dataset README](README.md#shopper-name-provenance):

```bash
.venv/bin/python datasets/generate_width_sweep.py --limit-corpus "$LIMIT_CORPUS"
```

The default output path is
`results/output_andor/test_length_sweep`. Generation uses seed 42 by default.
The recorded generation time before written-file validation was 811.2 seconds
on the machine used for the final artifact.

The generator refuses to overwrite an existing output directory. To reproduce
the dataset independently, provide a new path:

```bash
.venv/bin/python datasets/generate_width_sweep.py \
  --limit-corpus "$LIMIT_CORPUS" \
  --out results/output_andor/test_length_sweep_reproduction \
  --seed 42
```

## Interpretation

This construction provides a controlled test of retrieval under increasing
within-category disjunction. The shared corpus and paired skeletons remove
corpus variation and category-selection variation from comparisons across
widths. Exact-two test relevance prevents test difficulty from being
confounded by changes in the number of relevant documents.

Training relevance density is intentionally not fixed. It grows as accepted
sets widen, reflecting the actual increase in the number of corpus documents
that satisfy broader training queries. Results should therefore distinguish
the controlled test property, exactly two relevant documents at every width,
from the naturally increasing training density.

## Category and attribute vocabulary

The dataset uses a fixed vocabulary of 20 categories with 20 possible
attributes in each category. The names below are the exact identifiers stored
in the JSONL files.

### Brand (`brand`)

`aria_wear`, `loom_lab`, `nova_stitch`, `urban_thread`, `casa_cloth`,
`vivid_line`, `metro_loft`, `cotton_cove`, `highland_mode`, `echo_apparel`,
`amber_lane`, `silver_loom`, `blue_ridge`, `prism_attire`, `cedar_fashion`,
`moss_and_mill`, `velvet_arc`, `northbay_style`, `riverloom`, `solara_studio`

### Color (`color`)

`black`, `white`, `navy`, `charcoal`, `cream`, `beige`, `brown`, `red`,
`burgundy`, `pink`, `lavender`, `purple`, `blue`, `teal`, `green`, `olive`,
`yellow`, `orange`, `silver`, `gold`

### Garment type (`garment_type`)

`t_shirt`, `shirt`, `blouse`, `sweater`, `cardigan`, `hoodie`, `jacket`,
`coat`, `dress`, `skirt`, `trousers`, `jeans`, `shorts`, `blazer`, `vest`,
`jumpsuit`, `kurta`, `tunic`, `leggings`, `scarf`

### Material (`material`)

`cotton`, `linen`, `wool`, `silk`, `denim`, `polyester`, `nylon`, `rayon`,
`viscose`, `leather`, `suede`, `fleece`, `cashmere`, `bamboo`, `modal`,
`spandex`, `canvas`, `corduroy`, `satin`, `chiffon`

### Texture (`texture`)

`smooth`, `ribbed`, `waffle`, `brushed`, `quilted`, `pleated`, `sheer`,
`structured`, `crinkled`, `soft`, `rugged`, `lightweight`, `heavyweight`,
`stretch`, `breathable`, `insulated`, `matte`, `glossy`, `embroidered`,
`beaded`

### Fit (`fit`)

`slim`, `regular`, `relaxed`, `oversized`, `tailored`, `cropped`, `longline`,
`high_waist`, `low_rise`, `straight`, `tapered`, `bootcut`, `flared`, `boxy`,
`athletic`, `maternity`, `petite`, `plus`, `loose`, `compression`

### Size range (`size_range`)

`xs`, `small`, `medium`, `large`, `xl`, `xxl`, `petite_size`, `tall_size`,
`plus_size`, `one_size`, `kids`, `toddler`, `junior`, `maternity_size`,
`unisex_size`, `eu_36`, `eu_38`, `eu_40`, `eu_42`, `eu_44`

### Sleeve length (`sleeve_length`)

`sleeveless`, `short_sleeve`, `cap_sleeve`, `elbow_sleeve`,
`three_quarter_sleeve`, `long_sleeve`, `raglan_sleeve`, `balloon_sleeve`,
`puff_sleeve`, `bishop_sleeve`, `dolman_sleeve`, `cuffed_sleeve`,
`rolled_sleeve`, `adjustable_sleeve`, `detachable_sleeve`, `strapless`,
`spaghetti_strap`, `halter`, `one_shoulder`, `kimono_sleeve`

### Neckline or collar (`neckline_collar`)

`crew_neck`, `v_neck`, `scoop_neck`, `boat_neck`, `turtleneck`, `mock_neck`,
`collared`, `mandarin_collar`, `peter_pan_collar`, `shawl_collar`,
`notch_lapel`, `hooded`, `square_neck`, `sweetheart_neck`, `halter_neck`,
`wrap_neck`, `off_shoulder`, `henley_neck`, `zip_neck`, `polo_collar`

### Closure (`closure`)

`pullover`, `button_front`, `zip_front`, `snap_button`, `hook_eye`,
`tie_front`, `wrap_tie`, `drawstring`, `elastic_waist`, `buckle`, `velcro`,
`toggle`, `magnetic_closure`, `hidden_zip`, `side_zip`, `back_zip`, `lace_up`,
`clasp`, `no_closure`, `double_breasted`

### Pattern (`pattern`)

`solid`, `striped`, `checked`, `plaid`, `floral`, `geometric`, `polka_dot`,
`animal_print`, `paisley`, `abstract`, `colorblock`, `tie_dye`, `ombre`,
`herringbone`, `houndstooth`, `camo`, `graphic`, `embroidered_pattern`,
`jacquard`, `lace_pattern`

### Occasion (`occasion`)

`casual`, `office`, `party`, `wedding`, `travel`, `workout`, `lounge`,
`beach`, `festival`, `formal`, `semi_formal`, `outdoor`, `school`,
`date_night`, `interview`, `ceremony`, `hiking`, `commute`, `dinner`, `resort`

### Season (`season`)

`spring`, `summer`, `autumn`, `winter`, `monsoon`, `year_round`, `holiday`,
`festive`, `transitional`, `cold_weather`, `hot_weather`, `humid_weather`,
`dry_weather`, `windy_weather`, `evening`, `daytime`, `vacation`,
`back_to_school`, `festive_winter`, `rainy_day`

### Weather suitability (`weather`)

`breathable_hot`, `insulated_cold`, `water_resistant`, `waterproof`,
`windproof`, `quick_dry`, `moisture_wicking`, `thermal`, `uv_protective`,
`lightweight_layer`, `heavy_layer`, `rain_ready`, `snow_ready`,
`humid_friendly`, `wrinkle_resistant`, `stain_resistant`, `odor_resistant`,
`packable`, `sun_safe`, `cozy`

### Price tier (`price_tier`)

`budget`, `value`, `midrange`, `premium`, `luxury`, `outlet`, `sale`,
`under_25`, `under_50`, `under_100`, `investment`, `affordable_luxury`,
`designer`, `student_friendly`, `workwear_basic`, `capsule_wardrobe`,
`limited_edition`, `handcrafted`, `imported`, `local_maker`

### Care instruction (`care`)

`machine_wash`, `hand_wash`, `dry_clean`, `tumble_dry_low`, `line_dry`,
`wrinkle_free`, `iron_low`, `no_iron`, `delicate_cycle`, `colorfast`,
`pre_shrunk`, `wash_cold`, `spot_clean`, `bleach_free`, `easy_care`,
`quick_clean`, `steam_only`, `wash_inside_out`, `dry_flat`, `low_maintenance`

### Sustainability (`sustainability`)

`organic`, `recycled`, `fair_trade`, `vegan`, `cruelty_free`, `low_water`,
`natural_dye`, `biodegradable`, `upcycled`, `carbon_neutral`, `locally_made`,
`repairable`, `durable`, `plastic_free`, `responsibly_sourced`,
`slow_fashion`, `ethically_made`, `renewable_fiber`, `secondhand`, `zero_waste`

### Style (`style`)

`minimalist`, `classic`, `bohemian`, `streetwear`, `sporty`, `preppy`,
`vintage`, `modern`, `elegant`, `edgy`, `romantic`, `professional`, `chic`,
`rustic`, `glam`, `utilitarian`, `artsy`, `casual_style`, `formal_style`,
`resort_style`

### Target user (`target_user`)

`women`, `men`, `unisex`, `teens`, `kids`, `toddlers`, `maternity_user`,
`petite_user`, `tall_user`, `plus_user`, `athletes`, `professionals`,
`travelers`, `students`, `seniors`, `dancers`, `hikers`, `office_workers`,
`party_goers`, `minimalists`

### Accessory compatibility (`accessory_compatibility`)

`belt_friendly`, `scarf_pairing`, `blazer_layering`, `sneaker_match`,
`boot_match`, `heel_match`, `handbag_match`, `cap_match`, `jewelry_pairing`,
`watch_pairing`, `backpack_friendly`, `travel_bag_friendly`,
`gym_bag_friendly`, `raincoat_layer`, `cardigan_layer`, `coat_layer`,
`leggings_pairing`, `denim_pairing`, `formal_shoe_match`, `sandal_match`
