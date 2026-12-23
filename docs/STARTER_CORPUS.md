# Starter training text

Stratagem's first pretraining corpus is 88 English books that are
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
- tries Project Gutenberg's other official addresses if one fails, and prints
  each book's result so a failure shows its reason;
- waits 2 seconds between downloads to go easy on Project Gutenberg's servers.

This is a starter set: roughly 60 to 80 MB of 17th to early 20th century
fiction, plays, poetry, essays, philosophy and science writing. It is enough to check that training works end to end and to train a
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
| 1023 | Bleak House | Charles Dickens |
| 766 | David Copperfield | Charles Dickens |
| 580 | The Pickwick Papers | Charles Dickens |
| 786 | Hard Times | Charles Dickens |
| 145 | Middlemarch | George Eliot |
| 550 | Silas Marner | George Eliot |
| 6688 | The Mill on the Floss | George Eliot |
| 110 | Tess of the d'Urbervilles | Thomas Hardy |
| 153 | Jude the Obscure | Thomas Hardy |
| 107 | Far from the Madding Crowd | Thomas Hardy |
| 41 | The Legend of Sleepy Hollow | Washington Irving |
| 2147 | The Works of Edgar Allan Poe, Volume 1 | Edgar Allan Poe |
| 2148 | The Works of Edgar Allan Poe, Volume 2 | Edgar Allan Poe |
| 1952 | The Yellow Wallpaper | Charlotte Perkins Gilman |
| 160 | The Awakening | Kate Chopin |
| 2814 | Dubliners | James Joyce |
| 4217 | A Portrait of the Artist as a Young Man | James Joyce |
| 4300 | Ulysses | James Joyce |
| 5230 | The Invisible Man | H. G. Wells |
| 159 | The Island of Doctor Moreau | H. G. Wells |
| 140 | The Jungle | Upton Sinclair |
| 3825 | Pygmalion | George Bernard Shaw |
| 844 | The Importance of Being Earnest | Oscar Wilde |
| 100 | The Complete Works of William Shakespeare | William Shakespeare |
| 113 | The Secret Garden | Frances Hodgson Burnett |
| 271 | Black Beauty | Anna Sewell |
| 521 | Robinson Crusoe | Daniel Defoe |
| 829 | Gulliver's Travels | Jonathan Swift |
| 12 | Through the Looking-Glass | Lewis Carroll |
| 2097 | The Sign of the Four | Arthur Conan Doyle |
| 834 | The Memoirs of Sherlock Holmes | Arthur Conan Doyle |
| 108 | The Return of Sherlock Holmes | Arthur Conan Doyle |
| 62 | A Princess of Mars | Edgar Rice Burroughs |
| 78 | Tarzan of the Apes | Edgar Rice Burroughs |
| 1155 | The Secret Adversary | Agatha Christie |
| 863 | The Mysterious Affair at Styles | Agatha Christie |
| 10007 | Carmilla | J. Sheridan Le Fanu |
| 203 | Uncle Tom's Cabin | Harriet Beecher Stowe |
| 33 | The Scarlet Letter | Nathaniel Hawthorne |
| 1322 | Leaves of Grass | Walt Whitman |
| 23 | Narrative of the Life of Frederick Douglass | Frederick Douglass |
| 421 | Kidnapped | Robert Louis Stevenson |
| 1837 | The Prince and the Pauper | Mark Twain |
| 3176 | The Innocents Abroad | Mark Twain |
| 86 | A Connecticut Yankee in King Arthur's Court | Mark Twain |
| 245 | Life on the Mississippi | Mark Twain |
| 16389 | The Enchanted April | Elizabeth von Arnim |
| 1228 | On the Origin of Species | Charles Darwin |
| 3300 | The Wealth of Nations | Adam Smith |
| 34901 | On Liberty | John Stuart Mill |
| 1404 | The Federalist Papers | Alexander Hamilton, James Madison and John Jay |
| 147 | Common Sense | Thomas Paine |
| 7370 | Second Treatise of Government | John Locke |
| 5827 | The Problems of Philosophy | Bertrand Russell |
| 3207 | Leviathan | Thomas Hobbes |

License for all: Public domain in the USA (Project Gutenberg marking; header, footer and license text removed).

## More books

**Actions > Stratagem add more books > Run workflow** grows the book text to
about 1.5 GB (several thousand books), roughly the amount a 60-million
parameter model can use well at the byte level. It reads Project
Gutenberg's catalog, downloads English texts from Project Gutenberg's
mirrors (as its robot policy asks for bulk downloads), and for each book:

- skips any file whose header says it is copyrighted, so only books marked
  public domain in the USA are used;
- checks the language in the file's own header;
- removes Project Gutenberg's header, footer and license;
- skips another edition of a book already kept (same title and author) and
  any book whose text matches one already kept at three sample points.

The books above come first. Next comes non-fiction: science, maths, history,
technology and how-to, philosophy, law, medicine, music, art and reference
books, using the Library of Congress class in Project Gutenberg's catalog.
Subjects take turns, so no one subject crowds out the rest. Novels, poetry
and plays come after that. Each book's subject is recorded in
`books.txt.sources.json`. These books are old (mostly before 1930), so their
science and history can be out of date.

Downloads are cached in
`StratagemTraining\gutenberg-cache`, one file per book, so a second run
continues where the first stopped (each run downloads for up to 5 hours).
`books.txt.sources.json` lists every book, its source address and license.
