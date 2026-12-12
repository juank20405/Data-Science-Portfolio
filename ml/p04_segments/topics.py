"""The topics this project must demonstrate, and what each one means in this project.

Each entry is (inventory key, English label used in the notebook, meaning in the context of this project).
The notebook's glossary prints this table and a test fails if any topic was not demonstrated.
"""

TOPICS: list[tuple[str, str, str]] = [
    # ---- method topics every project repeats
    (
        "CRISP-DM",
        "CRISP-DM",
        "The order of work: business question, data, preparation, modelling, evaluation, deployment. The 13 chapters follow it.",
    ),
    (
        "EDA",
        "EDA",
        "Looking at the million till lines before modelling: what is broken in the file, how spend is spread, when members shop.",
    ),
    (
        "semilla",
        "seed",
        "The number that starts the random generator; with 20261212 the same club and the same results come out on every run.",
    ),
    (
        "reproducibilidad",
        "reproducibility",
        "Running the notebook again gives the same figures: fixed seed, pinned library versions, no step done by hand.",
    ),
    (
        "baseline",
        "baseline",
        "What the club does today and every method must beat: the RFM grid for segments, and suggesting the best seller at the checkout.",
    ),
    (
        "benchmark",
        "benchmark",
        "A fixed yardstick on the same data: plain k-means with five groups, against which every other clustering method is measured.",
    ),
    (
        "navaja de Occam",
        "Occam's razor",
        "Between two solutions that perform the same, keep the simpler one: k-means is kept unless another method is clearly better.",
    ),
    ("glosario aplicado", "applied glossary", "This table: every term, defined by what it did in this project."),
    (
        "d de Cohen",
        "Cohen's d",
        "How far apart two groups' averages are, in standard deviations: renewal intent of Champions against Hibernating members.",
    ),
    (
        "V de Cramér",
        "Cramér's V",
        "How strongly a group is associated with the preferred channel, from 0 (none) to 1 (perfect).",
    ),
    (
        "eta cuadrado",
        "eta squared",
        "The share of the variance of an outcome that lies between the groups: the effect size of an ANOVA. It is the yardstick used to compare the old grid with the new segments.",
    ),
    (
        "r de rango biserial",
        "rank-biserial r",
        "The chance that a random member of one group spends more next quarter than a random member of another, rescaled to run from -1 to 1.",
    ),
    (
        "odds ratio y riesgo relativo",
        "odds ratio and relative risk",
        "How much more likely a Champion is to come back next quarter than a Hibernating member, as a ratio of odds and as a ratio of probabilities.",
    ),
    # ---- tests between several groups
    (
        "ANOVA de una vía",
        "one-way ANOVA",
        "Tests whether the average of an outcome is the same in all groups. Used on renewal intent, where its assumptions hold.",
    ),
    (
        "ANOVA de Welch",
        "Welch's ANOVA",
        "The same question without assuming equal variances. Used on next-quarter spend, whose spread differs enormously between groups.",
    ),
    (
        "Kruskal-Wallis",
        "Kruskal-Wallis",
        "The same question on ranks, so that a few very large spenders cannot decide the answer.",
    ),
    (
        "MANOVA",
        "MANOVA",
        "Tests several outcomes at once (satisfaction and renewal intent together), taking their correlation into account.",
    ),
    (
        "M de Box (igualdad de covarianzas)",
        "Box's M (equality of covariances)",
        "Checks that the groups share one covariance matrix, which MANOVA assumes.",
    ),
    (
        "normalidad multivariada (Henze-Zirkler)",
        "multivariate normality (Henze-Zirkler)",
        "Checks that the outcomes are jointly normal within groups, which MANOVA assumes.",
    ),
    (
        "Tukey HSD",
        "Tukey HSD",
        "After an ANOVA, says which pairs of groups differ, keeping the overall error rate at 5%. Assumes equal variances.",
    ),
    (
        "Scheffé",
        "Scheffé's test",
        "The most cautious pairwise test: it stays valid for any comparison one may think of after seeing the data.",
    ),
    (
        "Games-Howell",
        "Games-Howell",
        "The pairwise test for groups with unequal variances: the companion of Welch's ANOVA.",
    ),
    ("Dunn", "Dunn's test", "The pairwise test on ranks: the companion of Kruskal-Wallis."),
    # ---- preparation and vocabulary
    (
        "RFM",
        "RFM",
        "Recency, frequency and monetary value: three numbers per member, scored 1 to 5, that marketing turns into five named groups. Today's segmentation.",
    ),
    (
        "distancia",
        "distance",
        "How different two members are, as one number computed from their columns. Every clustering method here starts from it, which is why the scale of the columns matters.",
    ),
    (
        "dimensionalidad",
        "dimensionality",
        "The number of columns that describe a member (23). More columns do not mean more information: noise columns blur the distances.",
    ),
    (
        "PCA",
        "PCA",
        "Principal component analysis: new axes, combinations of the original columns, ordered by how much of the variation they carry.",
    ),
    (
        "varianza explicada (PCA)",
        "explained variance (PCA)",
        "The share of the total variation that the first principal components keep; it tells how many are worth keeping.",
    ),
    (
        "t-SNE",
        "t-SNE",
        "A map in two dimensions that keeps neighbours together. Good for looking, not for measuring: distances between far groups mean nothing.",
    ),
    (
        "UMAP",
        "UMAP",
        "Another neighbour-preserving map, faster than t-SNE and a little more faithful to the overall layout.",
    ),
    (
        "autoencoder para representación",
        "autoencoder for representation",
        "A neural network trained to reproduce its input through a narrow middle layer; the middle layer is a compact description of the member.",
    ),
    # ---- clustering methods
    (
        "k-means",
        "k-means",
        "Puts k centres, assigns each member to the nearest one, moves each centre to the average of its members, and repeats.",
    ),
    (
        "k-means++",
        "k-means++",
        "A way to place the first centres far apart, so that k-means does not start, and end, in a poor arrangement.",
    ),
    (
        "k-medoides",
        "k-medoids",
        "Like k-means, but each centre is a real member (the medoid): robust to extreme accounts, and the centre can be shown as 'the typical member'.",
    ),
    (
        "k-prototypes",
        "k-prototypes",
        "k-means for mixed data: numbers plus categories such as the card type and the preferred channel.",
    ),
    (
        "clustering jerárquico aglomerativo",
        "agglomerative hierarchical clustering",
        "Starts with every member alone and merges the two closest groups, again and again, until one group is left.",
    ),
    (
        "criterios de enlace (simple, completo, promedio, Ward)",
        "linkage criteria (single, complete, average, Ward)",
        "The rule that says how far apart two groups are: their closest members, their farthest, the average, or the increase in spread if merged (Ward).",
    ),
    (
        "dendrograma",
        "dendrogram",
        "The tree that records the merges of hierarchical clustering; cutting it at a height gives the groups.",
    ),
    (
        "DBSCAN",
        "DBSCAN",
        "Groups are dense regions; members in sparse regions are labelled noise. Used here to see why the segments are not separate crowds, and to flag odd accounts.",
    ),
    ("HDBSCAN", "HDBSCAN", "DBSCAN over all density levels at once, so groups of different density can be found."),
    (
        "mezclas gaussianas (GMM)",
        "Gaussian mixtures (GMM)",
        "Each segment is a bell-shaped cloud; every member gets a probability of belonging to each one.",
    ),
    (
        "algoritmo EM",
        "EM algorithm",
        "How a mixture is fitted: guess the memberships (E), refit the clouds (M), repeat; the likelihood rises at every round.",
    ),
    (
        "clustering espectral",
        "spectral clustering",
        "Clusters a graph of nearest neighbours instead of the raw columns, so it can follow groups of any shape.",
    ),
    # ---- clustering metrics
    (
        "inercia",
        "inertia",
        "The sum of squared distances of members to their centre: what k-means minimises. It always falls when k grows.",
    ),
    ("método del codo", "elbow method", "Choose the k after which adding a group stops lowering the inertia by much."),
    (
        "silueta",
        "silhouette",
        "For each member, how much closer it is to its own group than to the next one: from -1 (wrong group) to 1 (clear).",
    ),
    (
        "Davies-Bouldin",
        "Davies-Bouldin",
        "The average similarity of each group to its most similar neighbour; lower is better.",
    ),
    ("Calinski-Harabasz", "Calinski-Harabasz", "Spread between groups divided by spread within groups; higher is better."),
    (
        "ARI",
        "ARI (adjusted Rand index)",
        "Agreement between the groups found and the true segments, corrected for chance: 0 is random, 1 is perfect. Only possible because the data is simulated.",
    ),
    ("NMI", "NMI", "Normalised mutual information: how much knowing the group tells about the true segment, from 0 to 1."),
    (
        "homogeneidad (clustering)",
        "homogeneity (clustering)",
        "1 when every group found contains members of a single true segment.",
    ),
    # ---- association rules
    (
        "Apriori",
        "Apriori",
        "Finds the sets of products often bought together level by level, counting only the candidates whose parts are all frequent.",
    ),
    (
        "FP-Growth",
        "FP-Growth",
        "Finds the same sets by compressing the receipts into a tree once, without generating candidates.",
    ),
    ("soporte", "support (of a rule)", "The share of receipts that contain all the products of the rule."),
    (
        "confianza",
        "confidence (of a rule)",
        "Of the receipts that contain the left-hand side, the share that also contain the right-hand side.",
    ),
    (
        "lift de la regla",
        "lift (of a rule)",
        "How many times more often the two sides appear together than if they were unrelated: 1 means no relation.",
    ),
    # ---- KPIs
    ("ingresos", "revenue", "What members paid over the window, net of returns."),
    ("AOV", "AOV (average order value)", "Revenue divided by the number of receipts."),
    (
        "frecuencia de recompra",
        "repurchase frequency",
        "Visits per member per month, and the share of members who come back in the next quarter.",
    ),
    ("margen bruto", "gross margin", "Revenue minus the cost of the goods sold; the number the club lives on."),
    (
        "CLV por segmento",
        "CLV by segment",
        "The gross margin a member of each segment is expected to bring over three years, given how many of them stay.",
    ),
]

ES_TO_EN = {es: en for es, en, _ in TOPICS}
MEANING = {en: text for _, en, text in TOPICS}
