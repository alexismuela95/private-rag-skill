# Private RAG

Language models can answer questions about technical documents, but they do not know the files of a person or a company, they can confuse similar values, and they do not control who is allowed to read each document. The objective of this project is to provide a search system for private documents that gives answers with their source, retrieves key values without modifying them, and applies access levels before the search.

The system has four components: (i) preparation of the documents, (ii) search by meaning and by words, (iii) a table of exact values, and (iv) access control. It can be adapted to any subject, for example a clinic, an office, a construction site or a university course, and the search runs on the user's own computer.

![A question, the answer of the language model and the section of the document where it was found](images/answer.png)

*Figure 1. Answer obtained from the example documents, with the section where it was found.*

## How to use it

**With an AI agent.** No programming is required. The folder [`skills/private-rag`](skills/private-rag) is copied to the skills folder of the agent, for example `.claude/skills/`, and the request is written in plain language:

> Create a RAG with the documents of this folder. The contracts are private and the rest is public.

The agent creates the access levels, prepares the documents, tests the search and answers with the sources.

**With commands.** After forking the repository, a new project is created, built and consulted as follows:

```bash
pip install -r requirements.txt
python skills/private-rag/scripts/rag.py init my-project --levels public private
# copy your documents to my-project/documents/public and my-project/documents/private
python skills/private-rag/scripts/rag.py build my-project
python skills/private-rag/scripts/rag.py search my-project "your question" --as private
```

The system reads PDF, Markdown and plain text files, and Word documents can be saved as PDF. A model of about 1 GB is downloaded the first time it is used. The documents of each project are excluded from Git, so they are not published with the fork.

## Method

### 1. Preparation of the documents

A language model only knows the information used in its training, and including all the files in each question is slow and expensive. Therefore, the documents are divided into sections with a single subject (**chunks**), so that only the relevant ones are given to the model. Each chunk is then converted into 768 numbers that represent its meaning (an **embedding**).

### 2. Search by meaning and by words

The question is converted into an embedding in the same way, and the chunks with the most similar meaning are selected. Figure 2 shows this comparison for the question "What do they do if it gets wet?". The nearest chunk is the section about rain, although the question does not contain that word.

![The question in the center and the chunks around it. The nearest one is Rain, with a similarity of 0.37](images/meaning.png)

*Figure 2. Similarity between a question and the chunks of the example.*

Embeddings are less effective with exact codes, such as `GB-14`, because a code has little meaning by itself. For this reason, the search by meaning is combined with a search by words, which is known as **hybrid search**.

### 3. Table of exact values

An embedding represents the subject of a sentence better than its numbers. Figure 3 shows that two loads of 24.5 and 245 tonnes have a similarity of 0.80, close to the 0.85 obtained by a sentence and its translation. This effect is not the same in all cases, since "The bridge is safe" and "The bridge is not safe" obtained 0.49.

![Similarity between pairs of sentences: a translation, 0.85; an opposite rule, 0.82; a load ten times greater, 0.80; a dose ten times greater, 0.75; another subject, 0.03](images/numbers.png)

*Figure 3. Similarity between pairs of sentences, calculated with the model used in this project.*

In engineering, a difference of this type can change a decision. Based on these results, the key values are stored in a separate table with their unit and their source, and the language model receives them together with the text. The system also verifies that each value is written in its document, and stops if it is not found.

### 4. Access control

Any text given to a language model can appear in its answer, even when the instructions ask it not to reveal it. For this reason, the permissions are applied before the search. Each access level has its own index, and the levels that are not permitted for a user are not opened.

[![The same question asked by the team and by the public. For the public, the folder with the answer is not opened](images/demo.gif)](https://alexismuela95.github.io/private-rag-skill/demo/)

*Figure 4. The same question with two access levels. The [demo](https://alexismuela95.github.io/private-rag-skill/demo/) can be used in the browser.*

For projects with several users, the same permissions can be applied in a [PostgreSQL](skills/private-rag/references/postgresql.md) database.

## Results

The system was tested with the documents of an invented Formula 1 team, which contain 44 chunks. The evaluation used 26 questions with a known answer (**golden questions**), which were written before the first measurement.

| Test | Result |
|---|---|
| Correct chunk among the first three | 22 of 26 |
| Exact codes | 5 of 5 |
| Questions in Spanish about documents in English | 6 of 6 |
| Restricted content shown without permission | 0 in 24 attempts |

In addition, Gemini answered 38 questions using only the chunks selected by the system. In 16 of them the chunks did not contain the answer, and in all 16 cases the model stated that the information was not available. The [answers](examples/f1/answers.csv) are included in this repository.

## Limitations

The example is small, so these results do not predict the performance with other documents. In four of the 26 questions the correct chunk was not among the first three, and in those cases the language model does not receive the information needed to answer. It is therefore recommended to prepare golden questions for each new project and to evaluate them with the command `check`.

The search is local, but the chunks found are given to a language model. If that model is an external service, those chunks leave the computer, and a local model should be used when this is not allowed.

The comparison of methods, the technical decisions and the remaining limitations are described in the [technical detail](docs/technical.md).

## About this project

I developed two systems of this type for my own work: a search engine for Formula 1 documents and an archive of engineering documents with access levels. This version combines what I learned in both, so that it can be reused by other people.

The regulations of the example are summarized from the [FIA](https://www.fia.com/regulation/category/110) documents: Sporting Regulations 2025 (Issue 5), Technical Regulations 2025 (Issue 3) and Technical Regulations 2026 (Section C, Issue 12). The official text prevails. Circuit data: [F1DB](https://github.com/f1db/f1db), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The team Andes Racing, its strategy and its set-up are fictional.

Author: [Alexis Muela](https://github.com/alexismuela95). Code under the [MIT License](LICENSE). Independent project, not associated with Formula 1, the FIA or any team.
