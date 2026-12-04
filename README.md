# luka-llm

Each small LLM experiment in this repo lives on its own branch. `main` holds only this note.

## Branches

- [`country-currency-qa`](https://github.com/wiktorjl/luka-llm/tree/country-currency-qa): a tiny model pretrained on country facts and fine-tuned for closed-book Q&A, such as "What is the currency of Japan?"
- [`from-scratch`](https://github.com/wiktorjl/luka-llm/tree/from-scratch): the TinyStories + countries model with the transformer and training loop written by hand in plain PyTorch (`scratch/`), built on the Hugging Face–tools version

To work on one:

```
git checkout country-currency-qa
```
