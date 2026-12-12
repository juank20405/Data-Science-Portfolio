"""The topics this project must demonstrate, and what each one means in this project.

Each entry is (inventory key, English label used in the notebook, meaning in the context of this project).
The notebook's glossary prints this table and a test fails if any topic was not demonstrated.
"""

TOPICS: list[tuple[str, str, str]] = [
    # ---- method topics every project repeats
    ("CRISP-DM", "CRISP-DM", "The order of work: business question, data, preparation, modelling, evaluation, deployment. The chapters follow it: what the company watches today, the texts, the models, the money, the rollout."),
    ("reproducibilidad", "reproducibility", "Anyone who runs the notebook gets the same figures: fixed seed, pinned library versions, a simulator that is part of the project (the stand-in for the language model included), and tests at the end."),
    ("semilla", "seed", "The number that starts the random generator; with 20271103 the same orders go wrong and the same customers write the same words on every run."),
    ("EDA", "EDA", "Looking before modelling: how many texts, how long, in which language, how the stars are spread, who writes, and what the surveys say by quarter and region."),
    ("d de Cohen", "Cohen's d", "A difference of means in units of spread. Used for the effort score of tickets solved at the first contact against the rest."),
    ("V de Cramér", "Cramér's V", "Strength of the link between two categories from 0 to 1; used for what a review complains about against the stars it gives."),
    ("eta cuadrado", "eta squared", "Share of the variation of a number that a grouping explains; here how much of a ticket's resolution time is explained by its category."),
    ("r de rango biserial", "rank-biserial r", "Effect size of the Mann-Whitney test: out of every pair made of a South ticket and a ticket from elsewhere, how much more often the first took longer."),
    ("odds ratio y riesgo relativo", "odds ratio and relative risk", "Two ways of comparing a rate between two groups; here how much more often a one-star review complains about delivery than a five-star review does."),
    ("baseline", "baseline", "What is done today, the reference for every gain: the average star rating by month, the category an agent picks for each ticket, and a quarterly survey."),
    ("benchmark", "benchmark", "What a careful analyst would try before any model: a list of keywords per topic, and counting the reviews that contain them."),
    ("navaja de Occam", "Occam's razor", "Between two answers that cannot be told apart, keep the simpler one. Here a logistic regression on word counts against a fine-tuned Transformer."),
    ("glosario aplicado", "applied glossary", "The glossary chapter: every term of this project defined by what it did here."),
    # ---- preparing text
    ("normalización de texto", "text normalisation", "Giving the same thing one spelling before counting anything: markup removed, order numbers and phone numbers masked, lower case, 'soooo' shortened, shorthand written out."),
    ("Tokenización", "tokenisation", "Cutting a text into the units a model counts or reads: whole words for the classical models, sub-word pieces learnt from the corpus for the Transformer."),
    ("tokens", "tokens", "The units themselves. A language model reads and is billed in tokens, not words: counted here with the project's own sub-word tokenizer to cost each prompt."),
    ("stemming", "stemming", "Chopping word endings off by rule so that 'delivered' and 'delivery' count as one; fast, and the result is not always a word."),
    ("lematización", "lemmatisation", "Replacing each word by its dictionary form ('was' becomes 'be'); cleaner than stemming, slower, and here it quietly removes a negation."),
    ("stopwords", "stop words", "Very common words that are usually dropped. Dropping 'not' and 'never' turns complaints into praise, so the list used here keeps them."),
    ("bolsa de palabras", "bag of words", "A text as the count of each word it contains, order forgotten; the input of the Naive Bayes models and the first logistic regression."),
    ("TF-IDF", "TF-IDF", "Word counts reweighted so that words found in few texts weigh more than words found everywhere; the input of the model that is finally used."),
    ("n-gramas", "n-grams", "Sequences of two or three words counted as units, so that 'not happy' and 'on hold' are seen as wholes."),
    # ---- classifying
    ("clasificación de texto", "text classification", "Assigning a text to categories learnt from labelled examples: here the overall sentiment and what the customer complains about."),
    ("análisis de sentimiento", "sentiment analysis", "Deciding whether a text is negative, neutral or positive overall; three classes, with 'neutral' covering mixed reviews."),
    ("Naive Bayes multinomial", "multinomial Naive Bayes", "A classifier that multiplies, per class, the probability of each word as many times as it occurs; assumes words are independent given the class."),
    ("Naive Bayes Bernoulli", "Bernoulli Naive Bayes", "The same idea using only whether each word is present or absent, so the absence of a word counts as evidence too; suited to short texts."),
    ("multiclase uno contra todos (OvR)", "multiclass one-vs-rest (OvR)", "Three classes handled with three yes/no models, each one class against the other two; the highest score wins."),
    ("multiclase uno contra uno (OvO)", "multiclass one-vs-one (OvO)", "Three classes handled with one model per pair of classes, which then vote; compared here with one-vs-rest on the same inputs."),
    ("clasificación multietiqueta", "multi-label classification", "One text, several labels at once: a review can complain about the delivery and the refund. One yes/no model per topic."),
    ("F1 macro", "macro F1", "The plain mean of the F1 of each class or topic: rare topics such as warranty count as much as frequent ones."),
    ("F1 micro", "micro F1", "One F1 computed over all decisions pooled: dominated by the frequent topics."),
    ("F1 ponderado", "weighted F1", "The mean of the per-topic F1 weighted by how many true cases each topic has; sits between micro and macro."),
    ("kappa de Cohen", "Cohen's kappa", "Agreement between two labellers beyond what chance gives; used between the two annotators, and between a simulated language model and the annotators."),
    # ---- vectors
    ("embeddings", "embeddings", "Dense vectors in which things used alike lie close together: words (Word2Vec, GloVe, FastText), sub-word tokens inside the Transformer, and whole sentences."),
    ("Word2Vec", "Word2Vec", "Word vectors learnt by predicting a word from its neighbours in a sliding window; trained here on the retailer's own texts."),
    ("GloVe", "GloVe", "Word vectors fitted to a table of how often each pair of words appears together; written out and trained here on the retailer's own texts."),
    ("FastText", "FastText", "Word2Vec built from character n-grams, so that a misspelt word still gets a vector close to the right one."),
    ("embeddings de oraciones", "sentence embeddings", "One vector per text, built so that texts with the same meaning are close; made here three ways without downloading anything (LSA, mean of word vectors, a small Transformer)."),
    ("búsqueda semántica", "semantic search", "Finding texts by meaning instead of by shared words: the nearest sentence vectors to the vector of the query."),
    ("base de datos vectorial", "vector database", "A store that keeps vectors with their records, answers 'which are the nearest to this one' quickly, and can filter while it searches; here FAISS plus a table."),
    # ---- without labels
    ("LDA (asignación latente de Dirichlet)", "LDA (latent Dirichlet allocation)", "A model in which each text is a mix of topics and each topic a distribution over words; fitted without labels to see what customers write about."),
    ("NMF (tópicos)", "NMF (topics)", "Topics by factorising the TF-IDF matrix into non-negative parts; compared with LDA on coherence and on how well the topics match the true ones."),
    ("aprendizaje semisupervisado (self-training con pseudoetiquetas)", "semi-supervised learning (self-training with pseudo-labels)", "Letting a model label the unlabelled texts it is surest about and learn from them again; tried here on 13,000 unlabelled reviews."),
    ("aprendizaje autosupervisado (preentrenamiento por enmascaramiento)", "self-supervised learning (masked pre-training)", "Learning from unlabelled text by hiding words and guessing them; done here on a small Transformer trained on the retailer's own unlabelled texts."),
    # ---- named things
    ("NER", "NER", "Named entity recognition: finding the products, people, places, dates, amounts and order numbers a text mentions, with their exact characters."),
    ("F1 de NER", "NER F1", "Precision and recall of whole entities: a hit needs the same characters and the same type; half an entity counts as a miss and a false alarm."),
    # ---- deep learning
    ("mecanismo de atención", "attention mechanism", "The operation that lets each token look at every other token of the text and take from each in proportion to its relevance; drawn here for one review."),
    ("Transformer", "Transformer", "A network made of attention layers and small dense layers; a small one is built here and trained three ways: from scratch, by masked pre-training and fine-tuning, and to predict the next token."),
    ("fine-tuning de un Transformer tipo BERT", "fine-tuning a BERT-type Transformer", "Continuing on the labelled reviews the training of an encoder that was first pre-trained by hiding words (the BERT recipe); done here in miniature with the project's own small encoder, nothing downloaded."),
    ("perplejidad", "perplexity", "How surprised a language model is by a text: the size of the list of equally likely words it is in effect choosing from. Used to compare language models and as an alarm for unusual text."),
    # ---- the language model
    ("LLM", "LLM", "A large language model: a Transformer trained to continue text, used through instructions. None is run here: a stand-in with stated error rates writes the answers, so that the measurements can be checked against known rates."),
    ("ingeniería de prompts", "prompt engineering", "Writing the instruction so that the model does the task: definitions, examples of solved cases, a fixed answer format, and a fence around text that must not be obeyed."),
    ("resumen automático", "automatic summarisation", "Turning a policy page into its rules in a few lines; by picking sentences, and with the abstractive summaries of the simulated language model."),
    ("RAG", "RAG", "Retrieval-augmented generation: find the passages of the rulebook that bear on a question and have a language model answer from them only; the search is real here and the answers come from the stand-in."),
    ("fidelidad (faithfulness) del RAG", "RAG faithfulness", "Whether an answer says only what its passages say; measured by checking that every amount, percentage and duration in the answer is in the passages."),
    ("relevancia del RAG", "RAG relevance", "Whether the answer addresses the question that was asked, and not another one that the passages also happen to answer."),
    ("tasa de alucinación", "hallucination rate", "Share of answers that state a specific fact found neither in the passages nor in the rulebook, including confident answers to questions the rulebook does not cover."),
    ("BLEU", "BLEU", "Overlap of word sequences between a summary and a reference, precision-minded and penalising short texts; shown to say little about whether a figure is right."),
    ("ROUGE", "ROUGE", "Overlap between a summary and a reference, recall-minded (ROUGE-1, ROUGE-2, ROUGE-L)."),
    ("METEOR", "METEOR", "Word-level overlap that also matches stems and penalises scrambled order; computed here without the synonym module."),
    # ---- indicators
    ("NPS", "NPS", "Net promoter score: share of customers who would recommend the retailer (9-10) minus share who would not (0-6), by quarter and region."),
    ("CSAT", "CSAT", "Customer satisfaction: share of 4 and 5 answers to a five-point question sent three days after delivery."),
    ("CES", "CES (customer effort score)", "How easy it was to get a problem solved, 1 to 7, asked when a support ticket closes."),
    ("tiempo de resolución", "resolution time", "Hours from opening a support ticket to closing it; the indicator the question-answering assistant is meant to move."),
]

ES_TO_EN = {es: en for es, en, _ in TOPICS}
MEANING = {en: meaning for _, en, meaning in TOPICS}
