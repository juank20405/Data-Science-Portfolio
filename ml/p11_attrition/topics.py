"""The topics this project must demonstrate, and what each one means in this project.

Each entry is (inventory key, English label used in the notebook, meaning in the context of this project).
The notebook's glossary prints this table and a test fails if any topic was not demonstrated.
"""

TOPICS: list[tuple[str, str, str]] = [
    # ---- method topics every project repeats
    ("CRISP-DM", "CRISP-DM", "The order of work: business question, data, preparation, modelling, evaluation, deployment. The chapters follow it: what HR does today, the exports, the list, the money, the model card."),
    ("reproducibilidad", "reproducibility", "Anyone who runs the notebook gets the same figures: fixed seed, pinned library versions, a simulator that is part of the project, and tests at the end."),
    ("semilla", "seed", "The number that starts the random generator; with 20270911 the same people are hired, the same ones resign and the same pilot is drawn on every run."),
    ("EDA", "EDA", "Looking before modelling: how many people leave and how, how long vacancies stay open and what they cost, who is absent, what the survey says, and which groups leave more."),
    ("d de Cohen", "Cohen's d", "A difference of means in units of spread. Used for the satisfaction of programme participants before and after (in units of the spread of the changes) and for each measurement of the leaver's profile."),
    ("V de Cramér", "Cramér's V", "Strength of the link between two categories from 0 to 1; used for the department and for where people work against whether they resigned."),
    ("eta cuadrado", "eta squared", "Share of the variation of a number that a grouping explains; here how much of a team's engagement score is explained by its department."),
    ("r de rango biserial", "rank-biserial r", "Effect size of the Mann-Whitney test: out of every pair made of a person who resigned and one who stayed, how much more often the first had more absence days."),
    ("odds ratio y riesgo relativo", "odds ratio and relative risk", "Two ways of comparing a rate between two groups; here the resignations of each small department against the other office functions, and the pilot's two arms."),
    ("baseline", "baseline", "What is done today, the reference for every gain: HR talks to people with 6 to 24 months of tenure in the three departments with most turnover."),
    ("benchmark", "benchmark", "What a careful analyst would try before any model: a spreadsheet table of past resignation rates by department and tenure, and the manager's own flight-risk mark."),
    ("navaja de Occam", "Occam's razor", "Between two answers that cannot be told apart, keep the simpler one. Here the logistic regression against the random forest: same list quality, and only one of them can be read."),
    ("glosario aplicado", "applied glossary", "Chapter 13: every term of this project defined by what it did here."),
    # ---- the topics of this project
    ("Exacta de Fisher", "Fisher's exact test", "A test for a two-by-two table that counts every possible table instead of using an approximation; the right one when a department has 20 or 30 people and the expected counts are below five."),
    ("t pareada", "paired t-test", "Compares two measurements of the same people by testing whether their individual changes average zero; used for satisfaction before and after the wellbeing programme."),
    ("T² de Hotelling", "Hotelling's T²", "The t-test for several measurements at once: asks whether the whole profile of the people who resigned differs from the profile of those who stayed, counting how the measurements move together."),
    ("M de Box (igualdad de covarianzas)", "Box's M (equality of covariances)", "The check Hotelling's test asks for: do the two groups share one covariance matrix? It failed here, so the version that lets each group keep its own was used."),
    ("regresión logística regularizada, árbol corto y Random Forest (rotación)", "regularised logistic regression, short tree and random forest (attrition)",
     "Three models of who will resign within six months: a logistic regression whose coefficients are shrunk (L1 or L2), a tree of depth three that fits on one page, and a forest of 150 trees."),
    ("LIME", "LIME", "An explanation of one prediction made by fitting a small linear model to the big model's answers around that person; shown with how much it changes from one run to the next."),
    ("PDP", "PDP (partial dependence)", "The model's average prediction when one input is set to each value in turn for everybody; here risk against pay position and against tenure, next to the true curve."),
    ("ICE", "ICE curves", "The same as a partial dependence plot, one line per person instead of the average; it shows whether the model treats everyone alike or reacts differently by person."),
    ("contrafactuales", "counterfactual explanations", "The smallest change in what the company controls (pay, a promotion, overtime, where the person works) that would take a person off the list, according to the model, checked against the simulator."),
    ("explicabilidad", "explainability", "Being able to say why the model gave this person this score, after the fact, for any model: SHAP values, LIME and counterfactuals do it for the forest."),
    ("tasa de rotación de personal", "staff turnover rate", "People who left in a period divided by the average headcount, split into resignations, dismissals, layoffs and retirements; the indicator the whole project tries to move."),
    ("tiempo de contratación", "time to hire", "Days from opening a vacancy to an accepted offer (and time to fill: to the first day). It is what makes a resignation expensive: the weeks the position is empty."),
    ("costo por contratación", "cost per hire", "Recruiting cost of a vacancy (advertising, agency fees, referral bonuses, recruiters' time, screening) divided by hires; one of the four parts of what a resignation costs."),
    ("ausentismo", "absenteeism", "Unplanned absence days over scheduled days. An indicator HR reports, and here also a signal: people who are looking for another job are absent more."),
    ("eNPS", "eNPS", "Employee net promoter score: share who would recommend the company as a place to work (9 or 10) minus share who would not (0 to 6), in points. Here it overstates, because the unhappy answer less."),
    ("Paridad demográfica", "demographic parity", "Are women and men, and each age group, put on the list at the same rate? Here they are not, mostly because the groups do not resign at the same rate."),
    ("igualdad de oportunidades", "equal opportunity", "Among the people who really resigned, was each group equally likely to have been on the list? This is the measure that says who misses out on a conversation they needed."),
    ("model card", "model card", "A one-page record of the model: what it is for and not for, the data, the results by group, the limits and who answers for it. Chapter 12."),
    ("impacto dispar (regla de los cuatro quintos)", "disparate impact (four-fifths rule)", "The selection rate of each group divided by that of the most selected group; below 0.8 is the usual warning sign in personnel decisions."),
    ("transparencia", "transparency", "Being able to see how the system works before any prediction is made: a model that can be read (coefficients, a tree), documented data and a written rule for its use."),
    ("sesgo algorítmico", "algorithmic bias", "A systematic error of the model against a group. Shown with the manager's flight-risk mark: managers mark women less, and a model that learns from the mark finds fewer of the women who leave."),
]

ES_TO_EN = {es: en for es, en, _ in TOPICS}
MEANING = {en: meaning for _, en, meaning in TOPICS}
