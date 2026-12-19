# Data dictionary: state_panel.csv

One row per state and year. 50 states and the District of Columbia, 1990 to 2022
(1,683 rows). No missing values.

| Column | Definition | Unit | Source |
|---|---|---|---|
| `state_fips` | Two-digit state FIPS code | code | - |
| `state` | State name | text | - |
| `state_abbr` | Postal abbreviation | text | - |
| `year` | Calendar year | year | - |
| `federal_mw` | Federal minimum wage, average over the year | nominal dollars per hour | Vaghul and Zipperer |
| `effective_mw` | Minimum wage in force in the state, average over the year: each day, the higher of the state and the federal minimum | nominal dollars per hour | Vaghul and Zipperer |
| `emp_total` | Employment, all private industries, annual average | jobs | BLS QCEW |
| `estabs_total` | Establishments, all private industries, annual average | count | BLS QCEW |
| `avg_pay_total` | Average annual pay, all private industries | nominal dollars per year | BLS QCEW |
| `emp_retail` | Private employment, retail trade (NAICS 44-45), annual average | jobs | BLS QCEW |
| `estabs_retail` | Private establishments, retail trade | count | BLS QCEW |
| `avg_pay_retail` | Average annual pay, private retail trade | nominal dollars per year | BLS QCEW |
| `emp_food_accom` | Private employment, accommodation and food services (NAICS 72), annual average | jobs | BLS QCEW |
| `estabs_food_accom` | Private establishments, accommodation and food services | count | BLS QCEW |
| `avg_pay_food_accom` | Average annual pay, private accommodation and food services | nominal dollars per year | BLS QCEW |

Sources: U.S. Bureau of Labor Statistics, Quarterly Census of Employment and Wages,
annual averages by industry, private ownership. Vaghul, K. and Zipperer, B.,
Historical State and Sub-state Minimum Wages, version 1.4.0.
