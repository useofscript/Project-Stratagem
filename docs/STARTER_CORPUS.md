# Starter training text

Stratagem's first pretraining corpus is 33 English books that are
in the public domain in the United States. They come from Project Gutenberg,
which marks each one as public domain in the USA. All are English originals
published before 1929, so no translator's copyright is involved.

No book text is stored in this repository. The runner downloads it:

- **Actions > Stratagem prepare training text > Run workflow**, or
- `python model/stratagem_model/public_corpus.py --output <path>\corpus.txt`

The downloader:

- checks each file's title and language before using it, and skips a book
  that doesn't match instead of using the wrong text;
- removes Project Gutenberg's header, footer and license text, which leaves
  plain public-domain text (Project Gutenberg's trademark license only applies
  to copies that keep its name and header);
- writes `corpus.txt.sources.json` next to the corpus with each book's source
  address, license, size and SHA-256 hash;
- never replaces an existing corpus, because a resumed training run refuses
  a corpus whose bytes changed. Use `--force` and a new checkpoint folder to
  rebuild it on purpose;
- waits 2 seconds between downloads to go easy on Project Gutenberg's servers.

This is a starter set: about 20 MB of 19th and early 20th century fiction and
essays. It is enough to check that training works end to end and to train a
small model, but it is not a representative general-purpose corpus. Modern
writing, code, technical text and conversations come later, each with its own
license record, as the roadmap describes.

| Gutenberg ID | Title | Author |
| --- | --- | --- |
| 1342 | Pride and Prejudice | Jane Austen |
| 158 | Emma | Jane Austen |
| 161 | Sense and Sensibility | Jane Austen |
| 105 | Persuasion | Jane Austen |
| 84 | Frankenstein | Mary Shelley |
| 11 | Alice's Adventures in Wonderland | Lewis Carroll |
| 1661 | The Adventures of Sherlock Holmes | Arthur Conan Doyle |
| 244 | A Study in Scarlet | Arthur Conan Doyle |
| 2852 | The Hound of the Baskervilles | Arthur Conan Doyle |
| 98 | A Tale of Two Cities | Charles Dickens |
| 1400 | Great Expectations | Charles Dickens |
| 730 | Oliver Twist | Charles Dickens |
| 46 | A Christmas Carol | Charles Dickens |
| 2701 | Moby-Dick | Herman Melville |
| 74 | The Adventures of Tom Sawyer | Mark Twain |
| 76 | Adventures of Huckleberry Finn | Mark Twain |
| 345 | Dracula | Bram Stoker |
| 174 | The Picture of Dorian Gray | Oscar Wilde |
| 43 | The Strange Case of Dr. Jekyll and Mr. Hyde | Robert Louis Stevenson |
| 120 | Treasure Island | Robert Louis Stevenson |
| 215 | The Call of the Wild | Jack London |
| 768 | Wuthering Heights | Emily Brontë |
| 1260 | Jane Eyre | Charlotte Brontë |
| 36 | The War of the Worlds | H. G. Wells |
| 35 | The Time Machine | H. G. Wells |
| 219 | Heart of Darkness | Joseph Conrad |
| 55 | The Wonderful Wizard of Oz | L. Frank Baum |
| 16 | Peter Pan | J. M. Barrie |
| 45 | Anne of Green Gables | L. M. Montgomery |
| 514 | Little Women | Louisa May Alcott |
| 205 | Walden | Henry David Thoreau |
| 236 | The Jungle Book | Rudyard Kipling |
| 64317 | The Great Gatsby | F. Scott Fitzgerald |

License for all: Public domain in the USA (Project Gutenberg marking; header, footer and license text removed).
