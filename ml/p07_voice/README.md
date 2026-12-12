# ML-07 · Voice of the customer: what reviews and tickets complain about, and how to measure a language model before trusting it

The project follows the texts through the whole chain: the customer indicators (NPS, CSAT, CES, resolution time),
agreement between two annotators, preparing text, a ladder of classifiers from Naive Bayes to logistic regression,
word vectors, topic models, named entities, learning from unlabelled text with a small Transformer, search by
meaning with a vector store, and a language model as labeller and as an assistant that answers from the rulebook.
An exam period opened once, a weekly watch that rings on three planted problems, the money, and a model card close it.

## What is simulated, and what is not

- **The data** come from `data_gen/simulate.py` (seed 20271103): an invented retailer, its orders, reviews, tickets,
  surveys and policy pages, with planted flaws and three planted problems. Nothing comes from an employer or a client.
- **The language model is simulated too.** No model is downloaded or run. `data_gen/responder.py` writes the answer
  that a model with stated error rates would give (two profiles, assumptions listed in that file). The prompts
  (`src/llm.py`), the parser, the search (`src/rag.py`), the marking and every metric are real code that runs on
  those answers, and the notebook checks that the measurements recover the planted rates.
- **Everything else is executed as written:** the classifiers, the word vectors, the topic models, the CRF, the small
  Transformer (trained from scratch on a CPU), the search and the FAISS store.

## Layout

    data_gen/lexicon.py, textgen.py, policies.py   the phrase bank, the text generator and the rulebook
    data_gen/simulate.py                            the retailer: orders, reviews, tickets, labels, surveys, truth
    data_gen/responder.py                           the stand-in for a language model
    src/text.py                                     repair, masking, tokens, stems, lemmas, language and spam rules
    src/voice.py                                    NPS, CSAT, CES, resolution time, weekly series, control chart, cost
    src/entities.py                                 rule-based reader and conditional random field
    src/semi.py                                     self-training
    src/rag.py                                      passages, BM25, TF-IDF, vector store, rank fusion, answer marking
    src/llm.py                                      prompts and parsers
    topics.py                                       the 64 topics and what each one did here

Shared helpers are in `ml/mlkit` (`nlp.py`, `tinyformer.py`, `wordvec.py`, `stats.py`, `compare.py`, `groups.py`, `story.py`).

## Run it

    pip install -r requirements.txt
    cd notebooks && jupytext --to ipynb ml07_voice_of_customer.py && jupyter nbconvert --execute --to notebook ml07_voice_of_customer.ipynb

It takes about eight minutes on two CPU cores and runs 15 tests; the last one fails if a figure quoted in the summary
is no longer what the code produces.
