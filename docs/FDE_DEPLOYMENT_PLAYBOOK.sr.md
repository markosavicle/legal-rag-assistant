# Plan uvođenja u 5 dana

Kako uvesti Legal RAG Assistant i njegove n8n čvorove u produkciju kod klijenta (advokatska kancelarija, HR služba, knjigovodstvena agencija) u jednoj vremenski ograničenoj nedelji. Svaki dan se završava nečim što klijent potvrđuje. Ako izlazni kriterijumi jednog dana nisu ispunjeni, sledeći ne počinje: neispravan indeks ili neizmerena polazna tačka postaju samo skuplji kada radni tokovi počnu da zavise od njih.

Sve u nastavku koristi komande i fajlove iz ovog repozitorijuma.

**Zatražiti pre 1. dana:**
- 20–50 reprezentativnih dokumenata: zakone po kojima rade, šablone ugovora, stvarne (anonimizovane) ugovore i anekse.
- 25 stvarnih pitanja iz njihovog sandučeta ili sistema za tikete, uz podatak ko je na svako odgovorio i kako.
- Sisteme evidencije u koje rezultati moraju da stignu (tabela, ERP, sistem za tikete) i alat za ćaskanje u kom se ti sistemi prate.
- Jednu imenovanu osobu koja odobrava pravne odgovore i jednog administratora koji preuzima n8n posle primopredaje.

---

## Dan 1: analiza, bezbednost i provera higijene podataka

**Izabrati jedan radni tok.** Mapirati gde pitanja stižu (mejl, Slack, formular), ko danas na njih odgovara, koliko to traje i koliko košta pogrešan odgovor. Prvo automatizovati putanju sa najvećim obimom. Ostale zapisati kao kasnije faze.

**Zaključati instalaciju pre nego što stigne ijedan dokument klijenta:**
- `API_KEY` u `.env` (`openssl rand -hex 32`). Svaki poziv osim `/` i `/health` tada zahteva `X-API-Key`.
- `docker compose -f docker-compose.yml -f docker-compose.server.yml up -d --build`. Baza nije izložena na hostu, a API i n8n dele privatnu Docker mrežu (`nginx-net`). n8n poziva `http://legal-rag-api:8000`, a API preko iste mreže poziva n8n webhookove.
- n8n kredencijali su šifrovani pomoću `N8N_ENCRYPTION_KEY` (`deploy/n8n/.env`). Obe tajne čuvati u klijentovom trezoru, ne u ćaskanju.
- Dogovoriti gde tekst dokumenata sme da ide. Dokumenti se šalju LLM provajderu radi vektorskih prikaza i odgovora. Ako to nije prihvatljivo, koristiti Azure OpenAI u njihovom regionu ili Ollama na njihovom hardveru. Promena provajdera je jedna izmena u `.env` (README, *AI providers*).

**Provera higijene podataka.** Prvo indeksirati korpus u probnu (staging) bazu, zatim pokrenuti:

```bash
docker compose exec api python -m scripts.validate_data --out eval/data_validation.json
```

Skripta izlazi sa statusom 1 na bilo koju grešku: dupli fajlovi ili tekst, prazni ili sićušni odlomci, pokvarena numeracija članova, nepostojeći datumi, ugovori bez ugovornih strana, PIB-a ili datuma, aneksi koji upućuju na datum ugovora koji ne postoji i odredbe van granica Zakona o radu. Svaki nalaz proći sa klijentom i odlučiti: ispraviti izvorni dokument, isključiti ga ili prihvatiti nalaz i zapisati zašto. Ništa ne ulazi u produkcioni indeks dok skripta ne izađe sa 0 ili dok za svaki preostali nalaz ne postoji zabeležena odluka. Čist indeks preneti pomoću `pg_dump -Fc` / `pg_restore`. Tako se prenose dokumenti, odlomci i keš vektorskih prikaza, pa se ništa ne računa dvaput.

`validate_data.py` čita polja ugovora regularnim izrazima napisanim za šablone iz primera. Za klijentove šablone ili dodati njihove formulacije u `FIELDS` (oko sat vremena) ili se osloniti na proveru zasnovanu na LLM-u od 4. dana.

**Zapisati granice ljudske kontrole** i dati ih osobi koja odobrava na potpis:

| Sistem radi sam | Čovek odobrava | Nikad se ne automatizuje |
|---|---|---|
| Indeksiranje, pretraga, nacrt odgovora sa izvorima, provera ugovora, označavanje onoga na šta ne ume da odgovori | Svaki odgovor koji izlazi iz firme; svaku izmenu ugovora; zatvaranje nalaza o usklađenosti | Slanje pravnog saveta bez pregleda; brisanje dokumenata iz radnog toka |

**Izlazni kriterijumi:** izabran jedan radni tok i imenovan vlasnik; API ključ i privatna mreža postavljeni; `validate_data` izlazi sa 0 na probnom indeksu ili svaki preostali nalaz ima zabeleženu odluku; tabela ljudske kontrole potpisana.

---

## Dan 2: indeksiranje korpusa i polazna evaluacija

**Indeksirati i proveriti uzorak.** `docker compose exec api python -m scripts.ingest_dir data`. Otvoriti pet dokumenata u veb interfejsu i proveriti da li odlomci prate njihovu strukturu: jedan član (`Član N` / `Члан N`) po odlomku, nastavci označeni sa `(nastavak)`. Ako dokumenti koriste druge naslove („Article 5“, „Tačka 3“), proširiti deljenje na odlomke. To je izmena u samom API-ju, a ne nešto što se krpi u radnom toku.

**Napraviti klijentov test skup:** 25 pitanja u `eval/<customer>.jsonl`, u formatu opisanom na početku `scripts/harness.py`. Uzeti ih iz stvarnih pitanja prikupljenih pre 1. dana, a referentne odgovore napisati sa njihovim stručnjakom. Kombinacija koja je ovde otkrivala stvarne greške: 10 činjeničnih, 5 o jednom konkretnom ugovoru, 3 u kojima se ugovor i zakon (ili aneks i njegov ugovor) razilaze, 4 na koja dokumenti ne odgovaraju, 3 sa pogrešnom pretpostavkom.

```bash
python -m scripts.harness eval/<customer>.jsonl --check            # test skup prema indeksu, bez LLM poziva
python -m scripts.harness eval/<customer>.jsonl --retrieval-only   # Hit@5 i MRR za svaki režim pretrage
python -m scripts.harness eval/<customer>.jsonl --judge-model <drugi model> --out eval/runs/<customer>-baseline
```

Izabrati režim pretrage sa najboljim pronalaženjem i sačuvati polazni izveštaj: to je broj prema kom se meri svaka kasnija izmena.

**Izlazni kriterijumi (ciljevi koje unapred treba dogovoriti sa klijentom):** Hit@5 ≥ 0,9; nijedan neutemeljen odgovor; svako pitanje bez odgovora odbijeno. Ako pretraga promašuje, odmah popraviti deljenje na odlomke ili korpus. Radni tokovi nad lošom pretragom to samo prikrivaju.

---

## Dan 3: glavni radni tok vođen događajima (Legal RAG Trigger + ljudski pregled)

**Instalirati i povezati.** U n8n-u: *Settings → Community Nodes → Install* `n8n-nodes-legal-rag`. Napraviti kredencijal *Legal RAG API* sa osnovnom adresom `http://legal-rag-api:8000` i API ključem. *Test* proverava oboje.

**Prijem sa pregledom.** Uvesti [`02-email-answer-slack-review.json`](../n8n-nodes-legal-rag/examples/02-email-answer-slack-review.json) (mejl → Ask → osoba koja odobrava dobija nacrt sa izvorima u Slacku → *Send reply / Don't send*) ili [`01-legal-qa-webhook.json`](../n8n-nodes-legal-rag/examples/01-legal-qa-webhook.json) za formular ili interni alat. Ako se odobravanje radi u Teams-u, zameniti Slack.

**Eskalacija bez prozivanja.** Uvesti [`05-unanswered-question-escalation.json`](../n8n-nodes-legal-rag/examples/05-unanswered-question-escalation.json). Legal RAG Trigger se pretplaćuje na `answer.flagged`, koji API šalje kad god `/ask` vrati `answered: false`, bez obzira na to koji je kanal pitao: veb aplikacija, mejl tok ili AI Agent. Svako pitanje bez odgovora stiže u `#legal-triage` za nekoliko sekundi, zajedno sa odlomcima koje je asistent pogledao.

**Dokazati vezu od početka do kraja:**
1. Aktivirati radni tok. `GET /webhooks` sada prikazuje njegovu adresu i događaje (tajna je maskirana).
2. `POST /webhooks/{id}/test` šalje potpisan događaj `webhook.test` i vraća HTTP status primaoca. 200 znači da ga je n8n primio i da je potpis ispravan.
3. Poslati pet pitanja iz test skupa (tri sa odgovorom, dva bez) kroz stvarni kanal prijema, sa stvarnom osobom koja odobrava.

**Izlazni kriterijumi:** stvarni nacrti su odobreni ili odbijeni u alatu koji osoba koja odobrava koristi; oba pitanja bez odgovora stigla su na trijažu; `GET /webhooks/{id}/deliveries` pokazuje da je svaka isporuka `delivered`.

---

## Dan 4: automatska provera usklađenosti

**Proveriti svaki novi dokument čim stigne.** Uvesti [`04-event-driven-contract-audit.json`](../n8n-nodes-legal-rag/examples/04-event-driven-contract-audit.json): `document.indexed` → *Audit Contract* → *IF has_violations* → upozorenje u `#legal-compliance` sa svakim nalazom i članom, uz jedan red po proveri u dnevniku. Čvor Google Sheets zameniti njihovim sistemom evidencije (Jira, ServiceNow ili čvor HTTP Request za ERP). Izlaz provere je ravan (`has_violations`, `violations_count`, `violations`, `extracted`), pa se mapira bez čvora Code.

**Kako provera odlučuje.** LLM samo čita polja (strane, PIB, zaradu, odmor, probni rad, trajanje, otkazni rok, datume) u strogu šemu. Odgovor koji se ne uklapa u šemu obara proveru umesto da se nagađa. Pravila su deterministički kod u `app/compliance.py`: odmor kraći od 20 radnih dana (čl. 69), probni rad duži od 6 meseci (čl. 36), ugovor na određeno duži od 24 meseca (čl. 37), otkazni rok zaposlenog van 15–30 dana (čl. 178), nepostojeći ili pogrešno poređani datumi, nedostajuća obavezna polja. `validate_data.py` koristi ista pravila, pa se grupna provera i provera uživo ne mogu razići.

**Kalibrisati sa njihovim pravnikom.** Pokrenuti proveru na deset ugovora čije probleme pravnik već zna, uključujući jedan sa namerno ubačenom manom kao `samples/aneks_ugovora_ana_jovic.txt` (18 dana odmora). Uporediti izvučena polja sa dokumentima, polje po polje. Polje koje model propusti pojavljuje se kao `missing_contract_field`, pa ga čovek pogleda umesto da tiho prođe.

**Naknadna obrada.** Dokumenti indeksirani pre postojanja radnog toka nikad nisu pokrenuli `document.indexed`. Pustiti ih jednokratnim tokom: Manual Trigger → *Document: Get Many* → *Audit Contract* → isti dnevnik.

**Izlazni kriterijumi:** svaka poznata mana u kalibracionom skupu je označena; pravnik potpisuje spisak pravila i odluku šta je upozorenje, a šta ide samo u dnevnik.

---

## Dan 5: primopredaja, nadzor i vlasništvo

**Pratiti webhookove.** Svaka isporuka je red u `webhook_deliveries` sa statusom, brojem pokušaja, HTTP kodom primaoca i greškom. Neuspele isporuke se ponavljaju 3 puta (posle 1, 2 i 4 sekunde) kod mrežnih grešaka, 5xx, 408 i 429, a isporuke koje su čekale kada je API stao nastavljaju se po ponovnom pokretanju. Ostaviti zakazanu proveru koja nekoga obaveštava:

```sql
SELECT s.url, d.event, d.response_code, d.error, d.created_at
FROM webhook_deliveries d JOIN webhook_subscriptions s ON s.id = d.subscription_id
WHERE d.status = 'failed' AND d.created_at > now() - interval '1 day';
```

ili po pretplati, `GET /webhooks/{id}/deliveries`.

**Uputstvo za rešavanje problema:**

| Simptom | Proveriti | Rešenje |
|---|---|---|
| Okidač se nikad ne pokreće | `GET /webhooks`: da li je adresa toka na spisku? `GET /webhooks/{id}/deliveries`: koja je greška? | Nije na spisku: ponovo aktivirati tok. `ConnectError`: API ne može da dohvati n8n `WEBHOOK_URL`; staviti oba na istu Docker mrežu |
| Izvršavanja okidača padaju sa 401 | Sačuvana tajna okidača više ne odgovara registraciji | Deaktivirati i ponovo aktivirati tok; registruje se sa novom tajnom |
| Pitanje bez odgovora nije eskalirano | `/ask` je za njega vratio `answered: true` | Dodati formulaciju odgovora u test za odbijanje u `tests/`, popraviti `REFUSAL` u `app/rag.py`, dodati pitanje u test skup |
| „Nema u dokumentima“ za nešto što ima | `harness --retrieval-only` za to pitanje; da li je dokument indeksiran? | Ponovo indeksirati ili popraviti deljenje na odlomke (problem 2. dana) |
| 502 „free daily quota is used up“ | Kvota provajdera | Promeniti `CHAT_MODEL` ili preći na plaćeni paket |
| Provera pada sa „did not return valid contract fields“ | JSON modela se nije uklopio u šemu | Pokrenuti ponovo jednom; ako se ponavlja, probati jači `CHAT_MODEL` za taj dokument |

**Ko šta menja posle primopredaje:**
- **Klijent menja radni tok** za sve što se tiče njegovog procesa: kanale i poruke, odobravaoce i rokove, koji događaji šta pokreću, kolone tabele, internu politiku strožu od zakona (npr. „označi sve ispod 25 dana odmora“ je IF nad `extracted.annual_leave_days`).
- **Traži izmenu čvora** kada bi inače svaki radni tok iznova gradio istu integracionu logiku: nova API operacija, nov način prijave, nov tip događaja.
- **Traži izmenu API-ja** kada se logika tiče podataka: nov zakon ili njegove granice, nov tip dokumenta, ponašanje pretrage ili odbijanja. Svaka takva izmena dolazi sa novim test slučajevima i pokretanjem evaluacije prema polaznoj tački.

**Predati:** polazni i završni izveštaj evaluacije, odluke o validaciji podataka, potpisanu tabelu ljudske kontrole, ovo uputstvo i spisak kredencijala sa njihovim vlasnicima.

**Izlazni kriterijumi:** klijentov administrator ponovo postavlja sistem od nule, pokreće `harness --check` i evaluaciju i dobija iste brojeve bez spoljne pomoći.

---

## Matrica odluka: poseban čvor, logika radnog toka, osnovni API ili protivljenje

Orijentaciona pravila, redom primene:
1. **Usprotiviti se** kada zahtev uklanja čoveka iz pravne odluke, zaobilazi mogućnost koja nedostaje u API-ju (prozivanje, struganje interfejsa) ili nema evaluaciju koja pokazuje da je potreban.
2. **Osnovni API** kada se logika tiče podataka (pravna pravila, šta se računa kao „odgovoreno“, pretraga), tako da veb interfejs, čvor, evaluacija i svaki radni tok dele jednu implementaciju.
3. **Poseban čvor** kada više radnih tokova treba istu integracionu logiku (prijava, potpisi, multipart otpremanje, oblikovanje odgovora) i ne treba je graditi u svakom.
4. **Logika radnog toka** za sve što je specifično za proces jednog klijenta, da bi to mogao da menja bez novog izdanja.

| Zahtev | Odluka | Zašto |
|---|---|---|
| „Pokreni tok kada se dokument indeksira“ | Čvor: Legal RAG Trigger (v0.2.0) | Prvo su bili potrebni odlazni webhookovi u API-ju; prozivanje prerušeno u okidač odbijano je do tada |
| „Proveri da događaji zaista dolaze od API-ja“ | Čvor | HMAC provera je ista u svakom toku; okidač je radi i odbija loše potpise sa 401 |
| „Proveri ugovore prema Zakonu o radu“ | Osnovni API + operacija čvora | Zakon važi za svakog poslodavca u Srbiji; jedan skup pravila služi API-ju, grupnoj validaciji i čvoru |
| „Izvuci naših pet stavki u našu tabelu“ | Radni tok | Spisak jednog klijenta ([primer 03](../n8n-nodes-legal-rag/examples/03-contract-intake-sheet.json)); menja ga bez izdanja |
| „Označi ugovore ispod 25 dana iz našeg kolektivnog ugovora“ | Radni tok | Interna politika preko zakona: IF nad `extracted.annual_leave_days` |
| „Šalji eskalacije u Teams, ne u Slack“ | Radni tok | Zamena jednog čvora |
| „Podrži drugi zakon sa njegovim granicama“ | Osnovni API | Nova pravila u `app/compliance.py`, sa test slučajevima i polaznim merenjem |
| „Automatski odgovaraj na pravne mejlove“ | Usprotiviti se | Tačnost od 98% i dalje znači oko 1 pogrešan odgovor na 50; model piše nacrt, čovek odobrava |
| „Proveravaj nove dokumente svakog minuta“ | Usprotiviti se | Koristiti `document.indexed`; prozivanje dodaje opterećenje i kašnjenje bez koristi |
| „Dotreniraj model na našim ugovorima“ | Usprotiviti se, zasad | Evaluacija pokazuje da pretraga nalazi pravi odlomak; prvo popraviti upite i podatke, a vratiti se na ovo samo ako je generisanje merljivo usko grlo |
