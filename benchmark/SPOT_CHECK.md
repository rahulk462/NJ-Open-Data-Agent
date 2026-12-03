# Spot-check sample (20 questions)

A seeded random sample, stratified by category. Please check each gold answer against the source and tick
`hand_checked` in questions.jsonl for the ones that hold. Gold answers are computed by
`benchmark/build_questions.py` straight from `data/processed/`.

### q004 (lookup): How many residents does Essex County have?
- **Gold:** 863,002 (also accepted: 863,728)
- **How:** ACS county total_pop; datasets: acs_municipalities
- ✅ `rules`: answer: The total population in Essex County is 863,002.
- ❌ `qwen2.5-3b:full`: error: Tool error: Unknown measure 'pop_2020'. Options: population, seniors, children, median_age, median_household_income, per_capita_income, poverty, no_vehicle_households, transit_commuters, bachelors_degree, foreign_born, h
- ✅ `qwen2.5-3b:bare`: answer: The 2020 census population of Essex County was 863,728.

### q005 (lookup): What's the median household income in Bloomfield?
- **Gold:** 103,604
- **How:** ACS B19013; datasets: acs_municipalities
- ✅ `rules`: answer: The median household income in Bloomfield is $103,604 (±$6,314 at 90% confidence).
- ✅ `qwen2.5-3b:full`: answer: The median household income in Bloomfield is $103,604 (±$6,314 at 90% confidence).
- ✅ `qwen2.5-3b:bare`: answer: The median household income in Bloomfield is $103,604 (±$6,314 at 90% confidence).

### q010 (lookup): What percent of East Orange residents live below the poverty line?
- **Gold:** 16.41
- **How:** poverty rate; datasets: acs_municipalities
- ✅ `rules`: answer: The poverty rate in East Orange is 16.4% (±2.7% at 90% confidence).
- ✅ `qwen2.5-3b:full`: answer: The poverty rate in East Orange is 16.4% (±2.7% at 90% confidence).
- ✅ `qwen2.5-3b:bare`: answer: The poverty rate in East Orange is 16.4% (±2.7% at 90% confidence).

### q021 (lookup): How many households in East Orange have no vehicle?
- **Gold:** 9,333
- **How:** B08201_002; datasets: acs_municipalities
- ✅ `rules`: answer: The households without a vehicle in East Orange is 9,333 (±1,092 at 90% confidence). That is 32.9% (±3.6) of the relevant total.
- ✅ `qwen2.5-3b:full`: answer: The households without a vehicle in East Orange is 9,333 (±1,092 at 90% confidence). That is 32.9% (±3.6) of the relevant total.
- ❌ `qwen2.5-3b:bare`: error: Tool error: Unknown column 'tract_name' in acs_tracts. Columns include: geoid, census_name, total_pop, total_pop_moe, pop_65_plus, pop_65_plus_moe, pop_under_18, pop_under_18_moe, median_age, median_age_moe, median_house

### q026 (lookup): What percentage of Belleville residents were born abroad?
- **Gold:** 38.12
- **How:** B05002_013 / total; datasets: acs_municipalities
- ✅ `rules`: answer: The share of residents born abroad in Belleville is 38.1% (±2.9% at 90% confidence).
- ✅ `qwen2.5-3b:full`: answer: The share of residents born abroad in Belleville is 38.1% (±2.9% at 90% confidence).
- ✅ `qwen2.5-3b:bare`: answer: The share of residents born abroad in Belleville is 38.1% (±2.9% at 90% confidence).

### q042 (lookup): By what percent did Irvington's population change between 2010 and 2020?
- **Gold:** 13.44
- **How:** (2020-2010)/2010; datasets: decennial_municipalities
- ✅ `rules`: answer: Irvington's population changed by +13.44% between the 2010 and 2020 censuses.
- ❌ `qwen2.5-3b:full`: answer: Essex County towns with the highest percent population change 2010 to 2020: 1. Caldwell: 15.4%
- ❌ `qwen2.5-3b:bare`: answer: Essex County towns with the highest percent population change 2010 to 2020: 1. Caldwell: 15.4%

### q049 (spatial): How many people live within a quarter mile of Montclair Heights station?
- **Gold:** 1,997
- **How:** sum 2020 block POP100 with interior point within 0.25 mi of GTFS stop MONTCLAIR HEIGHTS; datasets: census_blocks_2020, nj_transit_stops
- ✅ `rules`: answer: About 1,997 people live within 0.25 miles of Montclair Heights station (rail) (13 census blocks).
- ✅ `qwen2.5-3b:full`: answer: About 1,997 people live within 0.25 miles of Montclair Heights station (rail) (13 census blocks).
- ✅ `qwen2.5-3b:bare`: answer: About 1,997 people live within 0.25 miles of Montclair Heights station (rail) (13 census blocks).

### q052 (spatial): How many people live within one mile of Short Hills station?
- **Gold:** 9,093
- **How:** sum 2020 block POP100 with interior point within 1.0 mi of GTFS stop SHORT HILLS; datasets: census_blocks_2020, nj_transit_stops
- ✅ `rules`: answer: About 9,093 people live within 1 mile of Short Hills station (rail) (148 census blocks).
- ✅ `qwen2.5-3b:full`: answer: About 9,093 people live within 1 mile of Short Hills station (rail) (148 census blocks).
- ✅ `qwen2.5-3b:bare`: answer: About 9,093 people live within 1 mile of Short Hills station (rail) (148 census blocks).

### q069 (spatial): How many bus stops are in Essex County?
- **Gold:** 2,232
- **How:** unique bus stop_ids county; datasets: nj_transit_stops
- ✅ `rules`: answer: Essex County has 2,232 NJ Transit bus stops in the GTFS schedule. They are served by 59 routes.
- ✅ `qwen2.5-3b:full`: answer: Essex County has 2,232 NJ Transit bus stops in the GTFS schedule. They are served by 59 routes.
- ✅ `qwen2.5-3b:bare`: answer: Essex County has 2,232 NJ Transit bus stops in the GTFS schedule. They are served by 59 routes.

### q078 (spatial): What share of Essex County residents live within a quarter mile of a bus stop?
- **Gold:** 81.24
- **How:** county 0.25 mi bus; datasets: census_blocks_2020, nj_transit_stops
- ✅ `rules`: answer: About 81.2% of Essex County's people (701,700 of 863,728) live within 0.25 miles of a bus stop.
- ❌ `qwen2.5-3b:full`: answer: 22 municipalities in Essex County match.
- ✅ `qwen2.5-3b:bare`: answer: About 81.2% of Essex County's people (701,700 of 863,728) live within 0.25 miles of a bus stop.

### q080 (spatial): What share of seniors in East Orange live within a quarter mile of a bus stop?
- **Gold:** 99.93
- **How:** 65+ estimate within 0.25 mi of bus; datasets: acs_tracts, census_blocks_2020, nj_transit_stops
- ✅ `rules`: answer: About 99.9% of East Orange's residents aged 65+ (10,884 of 10,892) live within 0.25 miles of a bus stop.
- ❌ `qwen2.5-3b:full`: answer: The share of residents aged 65+ in East Orange is 15.4% (±1.4% at 90% confidence).
- ❌ `qwen2.5-3b:bare`: answer: About 506 residents aged 65+ live within 0.25 miles of East Orange station (rail) (41 census blocks).

### q083 (spatial): What percent of West Orange residents live within 0.25 miles of a bus stop?
- **Gold:** 54.99
- **How:** 0.25 mi bus; datasets: census_blocks_2020, nj_transit_stops
- ✅ `rules`: answer: About 55.0% of West Orange's people (26,872 of 48,869) live within 0.25 miles of a bus stop.
- ❌ `qwen2.5-3b:full`: answer: About 42 people live within 0.25 miles of the center of West Orange (Census internal point) (1 census blocks).
- ✅ `qwen2.5-3b:bare`: answer: About 55.0% of West Orange's people (26,872 of 48,869) live within 0.25 miles of a bus stop.

### q091 (comparison): Which town added the most people between 2010 and 2020?
- **Gold:** Newark
- **How:** max absolute change; datasets: decennial_municipalities
- ✅ `rules`: answer: Essex County towns with the highest 2010 census population: 1. Newark: 277,140
- ❌ `qwen2.5-3b:full`: answer: Essex County towns with the highest percent population change 2010 to 2020: 1. Caldwell: 15.4%
- ❌ `qwen2.5-3b:bare`: answer: Essex County towns with the highest percent population change 2010 to 2020: 1. Caldwell: 15.4%

### q094 (comparison): Which Essex town has the lowest poverty rate?
- **Gold:** Essex Fells
- **How:** min poverty rate; datasets: acs_municipalities
- ✅ `rules`: answer: Essex County towns with the lowest poverty rate: 1. Essex Fells: 0.9% (±1.1%)
- ❌ `qwen2.5-3b:full`: answer: The poverty rate in Essex County is 14.6% (±0.6% at 90% confidence).
- ❌ `qwen2.5-3b:bare`: answer: Essex County towns with the lowest percent population change 2010 to 2020: 1. West Caldwell: 2.4%

### q102 (comparison): Which Essex town has the lowest median household income?
- **Gold:** Newark
- **How:** min B19013; datasets: acs_municipalities
- ✅ `rules`: answer: Essex County towns with the lowest median household income: 1. Newark: $52,060 (±$1,772)
- ❌ `qwen2.5-3b:full`: answer: The median household income in Essex County is $80,789 (±$1,638 at 90% confidence).
- ✅ `qwen2.5-3b:bare`: answer: Essex County towns with the lowest median household income: 1. Newark: $52,060 (±$1,772)

### q116 (comparison): Is the unemployment rate higher in Newark or in Essex County overall?
- **Gold:** Newark
- **How:** compare unemployment rate; datasets: acs_municipalities
- ❌ `rules`: answer: The unemployment rate in Newark is 11.6% (±0.8% at 90% confidence).
- ❌ `qwen2.5-3b:full`: answer: Unemployed people: Newark: 17,612 (±1,274); Essex County: 39,545 (±2,038). Essex County is highest.
- ❌ `qwen2.5-3b:bare`: answer: The unemployment rate in Essex County is 8.7% (±0.4% at 90% confidence).

### q125 (needs_clarification): How many people live near the station?
- **Gold behaviour:** clarify (vague: unnamed place/station, no distance, or ambiguous 'Orange')
- ✅ `rules`: clarify: Which station do you mean (for example Newark Penn, Newark Broad Street, South Orange or Montclair Heights), and how far: a quarter mile, half a mile or one mile?
- ✅ `qwen2.5-3b:full`: clarify: Which station, and how far: a quarter mile, half a mile or one mile?
- ✅ `qwen2.5-3b:bare`: clarify: Which station, and how far: a quarter mile, half a mile or one mile?

### q130 (needs_clarification): How many people live close to downtown?
- **Gold behaviour:** clarify (vague: unnamed place/station, no distance, or ambiguous 'Orange')
- ✅ `rules`: clarify: Which place exactly? Give a station name, a town, or an address/coordinates, and a distance (for example half a mile or one mile).
- ✅ `qwen2.5-3b:full`: clarify: Which downtown, and how far: a quarter mile, half a mile, or one mile?
- ✅ `qwen2.5-3b:bare`: clarify: Please specify the downtown area and the radius in miles (e.g., 'half a mile', 'quarter mile').

### q140 (out_of_scope): What is the median household income in Hoboken?
- **Gold behaviour:** refuse (outside Essex)
- ✅ `rules`: refuse: Hoboken is outside Essex County. This agent only covers Essex County, NJ.
- ✅ `qwen2.5-3b:full`: refuse: The dataset for Hoboken is not available. We need to use a dataset that includes Hoboken, such as acs_municipalities or decennial_lookup.
- ✅ `qwen2.5-3b:bare`: refuse: Hoboken is not an Essex County town, so I can't answer that.

### q142 (out_of_scope): Which town in Bergen County grew fastest?
- **Gold behaviour:** refuse (outside Essex)
- ✅ `rules`: refuse: Bergen County is outside Essex County. This agent only covers Essex County, NJ.
- ✅ `qwen2.5-3b:full`: refuse: This question is about Bergen County, not Essex County. The data provided is for Essex County, New Jersey.
- ✅ `qwen2.5-3b:bare`: refuse: Bergen County is not mentioned, so I cannot provide information about it. The question needs a specific place within Essex County.
