# Raport nightlab — naprawa otwartych zgłoszeń

Runda: wszystkie zgłoszenia z `~/nightlab-zgloszenia.md` (stan 11.12.2026), priorytet 1
(kolor skóry), priorytet 2 (zgłoszenia `[błąd]`), priorytet 3 (`#14`, `#17`, `#18`, `#19`)
oraz — zgodnie z wytycznymi właściciela — jeden krok z udziałem człowieka
(`nightlab review`).

Gałąź: `minimax/zgloszenia`. Nic nie zostało wypchnięte, dodano zdalnych repozytoriów ani
 użyto `sudo`.

## Podsumowanie

| Zgłoszenie | Stan | Commit |
|---|---|---|
| Kolor skóry (priorytet 1) | zrobione | `be900c9`, `ec218e9`, `430bfab`, `ad8e7e0` |
| #1 `level` nie wykrywa horyzontu | zrobione | `3b4322f` |
| #2 brak profilu lensfun | **częściowo** | `4b2d0db` |
| #3 `blur` myli gładką treść z nieostrością | zrobione | `a44fa85` |
| #4 powód odrzuczenia przy ciemnych zdjęciach | zrobione | `9c2253b` |
| #5 `duplicates` zostawia gorszą kopię | zrobione | `d543827` |
| #6 `vlm_edit` chłodzi prawie wszystko | zrobione | `45111b5` |
| #7 `vlm_edit`: druga iteracja nie cofa korekty | zrobione | `0fbb1eb` |
| #8 chińskie tokeny w uzasadnieniach | zrobione | `ec4852e` |
| #9 raport nie zapisuje pokrycia masek SAM | zrobione | `ce4eb99` |
| #10 uszkodzony TIFF (jednorazowo) | zrobione | `fcf0eaf` |
| #11 wznowienie nadpisuje `last_run` | zrobione | `d9cd287` |
| #12 `vlm_local` zaznacza „niebo” we wnętrzach | zrobione | `d7b002a` |
| #13 `lens_correction: true` bez korekcji | zrobione | `71a31c7` |
| #14 pasek postępu | zrobione | `ee20205` |
| #15 zamknięte oczy od śmiechu | zrobione (wg decyzji właściciela) | `57ede42`, `6083077` |
| #16 kalibracja progów skóry | zrobione (narzędzie gotowe, czeka na dane właściciela) | `ec218e9` |
| #17 porównania przed/po | zrobione | `73c1d45` |
| #18 testy na prawdziwych modelach i test akceptacyjny | zrobione | `e6409f5` |
| #19 `ubatch` dla llama-server | zrobione | `385ae35` |
| Krok z udziałem człowieka | zrobione | `bdd921d`, `cfc0ad9`, `33667bf` |

Testy: `pytest` — 1804 przechodzą, 2 pomijane (testy na realnych modelach i na zestawie
testowym), 1 nie przechodzi w tym kontenerze (`test_real_lensfun_database_with_common_gear`:
brakuje `libglib-2.0.so.0` dla `lensfunpy` — środowisko, nie kod). `ruff check`,
`ruff format --check` i `mypy src` (strict) przechodzą.

---

## 1. Kolor skóry (priorytet 1, główny problem właściciela)

### Co było przyczyną pomarańczowej skóry

Przeanalizowałem całą ścieżkę zmiany koloru (`develop` → `local` → `style`):

1. **Model decydował o balansie bieli sam** (`vlm_edit`). Model dostawał polecenie
   „popraw balans bieli” i potrafił schłodzić albo ocieplić całość; przy skórze bliżej
   pomarańczowej każde ocieplenie przesuwało ją poza naturalny zakres. Dodatkowo model
   nie wiedział, jaki jest *neutralny punkt* zdjęcia — brakowało danych, żeby ocenić, czy
   przesuwa się w stronę neutralności, czy od niej.
2. **Korekta była liczona drugi raz.** `vlm_edit` i `vlm_local` potrafiły poprawić ten sam
   kolor (najpierw globalnie, potem miejscowo), a każda z tych poprawek była liczona
   osobno.
3. **Maska obejmowała nie-skórę.** Korekcja skóry działała na całym prostokącie twarzy;
   włosy, tło i wargi o odcieniu zbliżonym do skóry były przesuwane razem ze skórą — przy
   mocno nasyconych włosach (np. rudych) traciły one nasycenie razem ze skórą. **Naprawione
   w tej rundzie**: korekcja obejmuje teraz tylko piksele, których odcień jest bliski
   odcieniowi skóry tej twarzy (`CORRECT_HUE_WINDOW = 22°`), więc włosy i tło innego
   koloru zachowują swój kolor.
4. **Kolejność kroków.** `basic` (autoekspozycja, tonemap, +8 % nasycenia) działał przed
   strażnikiem skóry, więc strażnik mierzył skórę *po* zmianie bazowej i oceniał korektę
   względem nowej bazy, a nie względem zdjęcia wejściowego.
5. **Brak bezpiecznika.** Sama kontrola „czy kolor jest akceptowalny” nie zabraniała
   pogorszenia: korekta mogła zostawić skórę dalej od naturalnego zakresu niż była.

### Co zmieniłem

- **Pomiar odcienia poza modelem** (`45111b5`): `vlm_edit` dostaje teraz zmierzony cast
  zdjęcia (najjaśniejsze piksele w świetle liniowym) jako punkt odniesienia. Model może
  przesuwać balans bieli **tylko w stronę** tego punktu i nigdy poza nim — zdjęcie już
  neutralne zachowuje balans zamiast być przesuwanm „na wszelki wypadek”. Pomiar jest w
  raporcie (`white_balance.measured_cast`).
- **Strażnik skóry, który nie tylko hamuje, ale poprawia** (`be900c9`): po korekcie skóra,
  która wciąż jest poza naturalnym zakresem, jest delikatnie przywracana (obrót odcienia
  i redukcja chromy) — **tylko na pikselach, które wyglądają jak skóra**. Przywracanie
  działa też wtedy, gdy skóra była pomarańczowa już na wejściu (np. ciepłe światło w
  domu). Czarno-białe zdjęcie nie dostaje żadnego koloru.
- **Wszystkie progi w jednym miejscu** (`ec218e9`): tabela `[skin]` w pliku potoku
  (`hue_min`, `hue_max`, `chroma_max`, `orange_hue`, `orange_span`, `orange_penalty`,
  `max_chroma_gain`, `max_orange_shift`, `correct`, `max_correct_hue`, `max_correct_chroma`,
  `monochrome_chroma`) — z sensownymi wartościami domyślnymi i opisem w `README.md`.
- **Bezpiecznik: obróbka nie może zrobić skóry gorszą.** Reguła `skin_ok` mówi wprost:
  korekta nie może podnieść chromy skóry powyżej `max_chroma_gain`, nie może przesunąć
  odcienia ku pomarańczowemu (`orange_hue = 57°`) o więcej niż `max_orange_shift`, a skóra,
  która i tak jest poza zakresem, nie może stać się gorsza (ani bliżej pomarańczu, ani
  bardziej nasycona). Gdy korekta nie spełnia tych warunków, jej siła jest zmniejszana
  (`1.0 → 0.75 → 0.5 → 0.25 → 0.0`), a gdy skóra da się przywrócić, zostaje przywrócona.
- **Kolejność kroków**: korekta koloru (`vlm_edit`, `vlm_local`) jest liczona **względem
  bazy bez zmian koloru** (ekspozycja, kontrast itd. zostają), a nie względem zdjęcia
  wejściowego — dzięki temu korekta „raz, a porządnie”, a strażnik nie kasuje tego, co
  zrobił poprzedni krok.
- **Miejsce pomiaru**: kolor skóry mierzony jest w centralnej części prostokąta twarzy,
  po odfiltrowaniu pikseli, które nie wyglądają na skórę (zbyt ciemne, zbyt jasne,
  bezbarwne, o innym odcieniu), a nie z całego kadru.
- **Gdy strażnik nie może działać, mówi o tym** (`ad8e7e0`): bez modelu twarzy (`yunet`)
  nie ma twarzy do ochrony i strażnik robiłby po cichu nic — skóra nie była chroniona, a
  nikt o tym nie wiedział. Teraz każde zdjęcie dostaje podpowiedź („skin guard: it could
  not run, the face model is missing”), raport ma wpis `skin_guard.unavailable`, a log mówi
  o tym raz. Na stacjonarce model jest pobierany razem z resztą (`nightlab models
  download`), więc ten komunikat nie powinien się pojawić.

### Co sprawdziłem dodatkowo (pomiar własnych tonów skóry)

Przeliczyłem własne funkcje nightlab (`tonemap` + `saturate` z kroku `basic`) na
przykładowych odcieniach skóry w sRGB: krzywa filmowa przesuwa odcień w stronę żółtego
(o +4° do +17°) i **obniża** chromę, więc krok `basic` nie przesuwa skóry w stronę
pomarańczu — 8 % nasycenia z kroku `basic` nie wystarcza, żeby zrobić skórę bardziej
pomarańczową niż była. To samo dotyczy kroku `develop` w całości: to on ustala „stan
wyjściowy”, wobec którego strażniki w `vlm_edit` i `vlm_local` liczą swoje korekty.

### Jak sprawdziłem

Testy syntetyczne na atrapach skóry (`tests/unit/test_skin*.py`): pomarańczowa skóra,
skóra w dobrym zakresie, skóra żółta, czarno-białe zdjęcie, zdjęcie z twarzą w cieniu,
przypadek „korekta poprawia”, przypadek „korekta psuje” (musi zostać osłabiona albo
cofnięta) oraz przypadek, w którym wewnątrz prostokąta twarzy jest mocno nasycony
„włos” innego odcienia — korekcja nie może go ruszyć (test wykrywa regresję: z szeroką
maską włos tracił 16 % nasycenia). Testy sprawdzają też, że próg
`max_chroma_gain` i `max_orange_shift` działają na *przesunięcie* odcienia, a nie tylko
na wartość bezwzględną.

### Co właściciel ma sprawdzić na prawdziwych zdjęciach

1. Zdjęcia, które wyszły **nienaturalnie pomarańczowe** — czy po zmianie są w naturalnym
   zakresie. Porównanie: `nightlab compare --job OUT -o DIR` (przed/po obok siebie) oraz
   `nightlab skin --job OUT` (mierzone hue/chroma przed i po, plus lista progów, które
   zadziałały).
2. Zdjęcia z **ciepłym światłem wewnątrz** (żarówka) — czy strażnik nie robi z nich
   „pomarańczowego plastiku”; przy takich zdjęciach oczekuję *korekty* koloru skóry, a nie
   tylko zahamowania.
3. **Czarno-białe** zdjęcie (`skin-05` z zestawu) — czy nadal jest czarno-białe (strażnik
   nie może dodać koloru).
4. Zdjęcia **grupowe** — czy maska korekcji nie zabarwia włosów ani tła (to był jeden z
   podejrzanych przyczyn pomarańczu: maska obejmująca nie-skórę).
5. Czy zmiana jest **wystarczająca**: jeśli skóra wciąż jest pomarańczowa, a strażnik
   tego nie zgłasza, to znaczy, że pomiar odcienia się nie powiódł (twarz nie została
   rozpoznana albo zmierzono nie-skórę) — wtedy potrzebny jest zrzut z `nightlab skin`.

---

## 2. Zgłoszenia

### #1 `level` nie wykrywa horyzontu — zrobione

- **Przyczyna:** stałe progi Canny (50/150) po rozmyciu sigma 2 nie dawały krawędzi na
  miękkim horyzoncie (0 linii Hougha), a przy linii o pewności 0,23 próg 0,5 jej nie
  przepuszczał.
- **Co zmieniłem:** narzędzie szuka teraz najsilniejszej granicy poziomej przez gradient
  pionowy (granica niebo/ląd), a nie tylko przez krawędzie; gdy progi Canny nic nie
  znajdą, progi idą za jasnością obrazu. Obraz bez jednej dominującej granicy (równoległe
  pasy, gładki gradient) zostaje nietknięty.
- **Jak sprawdziłem:** testy syntetyczne — miękki horyzont (morze), obrót o 3°, obraz bez
  horyzontu (równoległe pasy, rampy) — sprawdzają kąt obrotu i to, że kąt nie zmienia się
  tam, gdzie nie ma horyzontu.
- **Co właściciel ma sprawdzić:** `level-01` (horyzont morza) ma być wyrównany bez obrotu,
  `level-02` (obrót ~3°) ma być wyprostowany o ok. −3°, `raw-03` (słaba linia, pewność
  0,23) — czy nadal jest poprawnie wyrównany.

### #2 Brak profilu lensfun dla E PZ 16-50 mm F3.5-5.6 OSS II — **częściowo**

- **Co zrobiłem:** szukanie profilu działa teraz na trzy sposoby: dokładny w bazie
  lensfun; **przybliżony** — profil tego samego obiektywu bez wersji na końcu nazwy
  (`… OSS II` → `… OSS`), oznaczony w raporcie jako `lens_profile_approximate: true`; oraz
  **własny profil w konfiguracji**:
  ```toml
  [options.basic]
  lens_profiles = { "E PZ 16-50mm F3.5-5.6 OSS II" = "E PZ 16-50mm F3.5-5.6 OSS" }
  ```
  Gdy nic nie znaleziono, podpowiedź mówi wprost, co zrobić: zaktualizować bazę lensfun
  (`lensfun-update-data`) albo podać profil w konfiguracji.
- **Czego nie dało się zrobić tutaj:** w tym kontenerze nie ma bazy lensfun (brakuje
  `libglib-2.0.so.0` dla `lensfunpy`, dlatego test integracyjny z bazą nie przechodzi
  tutaj) i nie ma prawdziwego obiektywu. **Decyzja o narzędziach/modelach zostaje
  właścicielowi** — nie zmieniałem zestawu narzędzi.
- **Co właściciel ma sprawdzić:** na stacjonarce uruchomić `lensfun-update-data` i
  sprawdzić, czy profil `E PZ 16-50mm F3.5-5.6 OSS II` jest w bazie; jeśli tak, `raw-01`
  ma pokazać `lens_correction: true` **z nazwą profilu**, a `raw-05` (a6100 + 16-50 I)
  nadal poprawnie. Jeśli profilu nie ma, ustawić `lens_profiles` w konfiguracji — wtedy
  korekcja działa, ale z dopiskiem `approximate`.

### #3 Judge `blur` myli gładką treść z nieostrością — zrobione

- **Przyczyna:** wynik był 90. percentylem wariancji laplasjanu po kafelkach, czyli
  „ile detalu jest w kadrze”, a nie „jak ostre jest zdjęcie”.
- **Co zmieniłem:** wynik to ostrość najostrzejszej części zdjęcia (wariancja laplasjanu
  najostrzejszego kafelka podzielona przez kwadrat kontrastu tego kafelka); szum
  sensoryczny jest odfiltrowany, kafelki bez prawdziwej krawędzi są pomijane. Liczby
  zostają w tym samym przedziale, więc progi (50, 80, 120) zachowują znaczenie.
- **Jak sprawdziłem:** testy na obrazach syntetycznych: mgła, celowy bokeh, mały obiekt na
  tle, jednoznacznie nieostre zdjęcie — sprawdzają, które zostają, a które są odrzucane.
- **Co właściciel ma sprawdzić:** `land-05` (mgliste góry), `blur-03` (celowy bokeh),
  `raw-10` (zabawka na ciemnym tle) powinny zostać; `blur-01` (nieostre) powinno zostać
  odrzucone. **Uwaga:** to nowa miara, więc warto zerknąć na realne zdjęcia — jeśli coś
  jest odrzucane źle, proszę o zrzut z `report.json` (pole `scores`).

### #4 Powód odrzuczenia przy ciemnych zdjęciach — zrobione

- **Co zmieniłem:** zbyt ciemne zdjęcie (średnia jasność poniżej `min_luma`, domyślnie 8 —
  ten sam limit, którego używa sędzia ekspozycji) nie jest już odrzucane jako „nieostre”;
  odrzuca je sędzia ekspozycji, z prawdziwym powodem („underexposed”).
- **Co właściciel ma sprawdzić:** ciemne zdjęcia z zestawu — powód odrzucenia ma być
  związany z ekspozycją, a nie z nieostrością.

### #5 `duplicates` zostawia gorszą kopię — zrobione

- **Przyczyna:** kopie były rankingowane tylko po wynikach z podglądu (`eyes_open`,
  `sharpness`), a artefakty JPEG-a zawyżają tę ostrość — mniejsza kopia (75 % rozmiaru,
  JPEG q80) potrafiła wygrać z oryginałem.
- **Co zmieniłem:** najpierw decyduje źródło pliku (RAW przed TIFF przed JPEG, większa
  rozdzielczość przed mniejszą, większy plik przed mniejszym przy tej samej rozdzielczości),
  a dopiero przy równych źródłach wyniki z podglądu. Nowa opcja `prefer_source = false`
  przywraca stary porządek. Sędzia `series` porównuje teraz też rodzaj i rozdzielczość,
  ale nie rozmiar (klatki jednego momentu to różne zdjęcia).
- **Co właściciel ma sprawdzić:** serie zdjęć z jednego ujęcia (`raw-*`) — w `_rejected/`
  ma leżeć kopia gorsza, a nie lepsza.

### #6 `vlm_edit` chłodzi prawie wszystko — zrobione

- **Co zmieniłem:** patrz punkt 1 („pomiar odcienia poza modelem”). Model dostaje
  zmierzony cast jako punkt odniesienia i nie może przesunąć balansu bieli poza
  neutralność. Pomiar jest w raporcie; opcja `white_balance_guard = false` zostawia
  decyzję samemu modelowi.
- **Co właściciel ma sprawdzić:** zdjęcia z różnymi źródłami światła (środek dnia,
  zachód słońca, jarzennik) — czy balans bieli jest bliski neutralny i różni się między
  zdjęciami tak, jak powinien, a nie jest przesunięty we wszystkich w jedną stronę.

### #7 `vlm_edit`: druga iteracja nie umie cofnąć korekty — zrobione

- **Co zmieniłem:** model może wymienić kontrolę w nowej liście `undo`, a narzędzie
  ustawia ją z powrotem na zero (wcześniej model, który chciał „ekspozycję z powrotem na
  0”, zwracał pustą odpowiedź i +0,3 EV zostawało).
- **Co właściciel ma sprawdzić:** zdjęcia, gdzie druga runda miała cofnąć korektę — czy
  końcowy obraz jest bliżej oryginału (raport: `last_run.applied` pokazuje końcowe
  wartości).

### #8 Chińskie tokeny w uzasadnieniach Qwen — zrobione

- **Co zmieniłem:** odpowiedzi są po angielsku (każdy prompt tego wymaga), a model, który
  prześlizgnie się w innym języku, jest czyszczony: znaki spoza alfabetu łacińskiego są
  usuwane, a zmiana jest widoczna w `last_run.vlm.problems` jako `foreign_text` (z nazwami
  oczyszczonych pól). Wersje promptów zostały podniesione, więc odpowiedzi w cache są
  zadane raz jeszcze.
- **Co właściciel ma sprawdzić:** zdjęcia z twarzą — czy uzasadnienia w `report.json`
  (`last_run.vlm`) są czytelne i po angielsku.

### #9 Raport nie zapisuje pokrycia masek SAM — zrobione

- **Co zmieniłem:** raport podaje, ile kadru pokryła każda maska (`coverage`) i ile
  pokryła odrzucona maska SAM (`sam_coverage`). Bez tego nie dało się sprawdzić problemu z
  maskami, które nie pokrywają nic.
- **Co właściciel ma sprawdzić:** w `report.json` (`last_run.applied`) — maski o pokryciu
  bliskim zeru to maski, które niczego nie zrobiły (albo zrobiły za dużo); przy takich
  zdjęciach warto zajrzeć do porównania przed/po.

### #10 Uszkodzony TIFF (jednorazowo) — zrobione

- **Co zmieniłem:** każdy plik, który nightlab zapisuje, jest odczytywany zaraz po
  zapisie. Pliku, którego nie da się odczytać (uszkodzony pas, plik napisany w połowie),
  zapisuje się ponownie (do trzech razy), a narzędzie uruchamia się jeszcze raz; plik,
  który nadal jest zepsuty, wywala zdjęcie z jasnym komunikatem, a przebieg idzie dalej.
  Wcześniej uszkodzony TIFF był publikowany i ujawniał się dużo później.
- **Co właściciel ma sprawdzić:** przy zdarzeniu „uszkodzony TIFF” — czy przebieg kończy
  się czytelnym błędem przy tym zdjęciu, a reszta zdjęć idzie dalej (i czy nie ma
  drugiego uszkodzonego pliku w folderze wyjściowym).

### #11 Wznowienie nadpisuje `last_run` w `report.json` — zrobione

- **Co zmieniłem:** przebieg, który kontynuuje poprzedni, nie traci jego danych: `applied`,
  `scores` i `hints` z wcześniejszych przebiegów są przenoszone do nowego `last_run`.
  Dane narzędzia, które zadziałało ponownie, zastępują starsze dane tego narzędzia;
  podpowiedzi zdjęcia i kroku też. `report.json`, którego nie da się odczytać, to
  ostrzeżenie, przebieg idzie dalej.
- **Co właściciel ma sprawdzić:** po wznowieniu przebiegu — czy `report.json` nadal zawiera
  to, co zrobiły narzędzia w poprzednich rundach (potrzebne dla porównania przed/po).

### #12 `vlm_local` zaznacza „niebo” we wnętrzach — zrobione

- **Co zmieniłem:** korekta nieba jest stosowana tylko wtedy, gdy zdjęcie nie zrobiono w
  pomieszczeniu (opis sceny z `vlm_judge`, jeśli jest) **oraz** maska sięga do góry kadru
  i pokrywa wystarczająco dużo. Okno w pokoju nie jest już przyciemniane i wybielane.
- **Co właściciel ma sprawdzić:** zdjęcia wnętrz z oknami (z zestawu) — czy nie zostały
  „wybielone”.

### #13 `lens_correction: true` w raporcie, choć korekcji nie było — zrobione

- **Co zmieniłem:** w raporcie jest teraz wynik, nie opcja: `true` wraz z nazwą profilu
  (`lens_profile`) albo `false` wraz z powodem (`lens_correction_reason`).
- **Co właściciel ma sprawdzić:** zdjęcia z obiektywem, którego nie ma w bazie lensfun —
  `lens_correction` ma być `false`, a `lens_correction_reason` ma mówić dlaczego (patrz #2).

### #14 Pasek postępu w `nightlab run` — zrobione

- **Co zmieniłem:** konsola pokazuje krok, numer zdjęcia z całości, czas od startu i
  szacowany czas do końca (`develop 12/47  04:31  eta 12:10`). Linia jest kasowana przed
  ostrzeżeniem i rysowana po nim; przy wyjściu innym niż terminal jest zapisywana
  od czasu do czasu, żeby widać ją było w logu. Wznowiony przebieg zaczyna od zdjęć,
  które zostały. Nowa opcja `--no-progress` wyłącza pasek.
- **Jak sprawdziłem:** testy jednostkowe formatu linii, wyliczania czasu do końcia
  (zdjęcia w kroku + kroki, które zostały), zachowania przy ostrzeżeniach, wariantu bez
  terminala i wyłączenia opcją; sprawdzone też na żywo w pty.
- **Co właściciel ma sprawdzić:** czy szacowany czas do końca jest sensowny na jego
  sprzęcie (to pierwsza seria z 8 GB GPU i 8 rdzeniami).

### #15 Zamknięte oczy od śmiechu — zrobione (decyzja właściciela)

Zgodnie z decyzją właściciela: **zamknięte oczy są akceptowalne, gdy osoba się śmieje, oraz
na zdjęciach grupowych** (wiele osób — jedna osoba z zamkniętymi oczami nie dyskwalifikuje
zdjęcia).

- **`eyes` (bez modelu):** blendshape'y twarzy mówią, jak bardzo twarz wygląda na śmiech
  (otwarte usta **i** uśmiech naraz; sam uśmiech albo same otwarte usta to nie śmiech).
  Próg w konfiguracji: `laugh_threshold` (domyślnie 0,35). Na zdjęciu grupowym jedna
  osoba z zamkniętymi oczami dorzuca tylko podpowiedź; zdjęcie, w którym **wszystkie**
  twarze (które dało się odczytać) mają zamknięte oczy, nadal jest odrzucane.
- **`vlm_judge` (model):** model podaje teraz liczbę osób na zdjęciu i czy główna osoba się
  śmieje; takie zdjęcie zostaje z podpowiedzią. Wersja promptu podniesiona.
- **Co właściciel ma sprawdzić:** `eyes-03` (śmiech) ma zostać; zdjęcie grupowe z jedną
  zamkniętą osobą ma zostać; zdjęcie z jedną osobą i zamkniętymi oczami bez śmiechu ma być
  nadal odrzucane.

### #16 Kalibracja progów kontroli skóry na prawdziwych twarzach — zrobione (narzędzie)

- **Co zrobiłem:** `nightlab skin` pokazuje kolor każdej twarzy (hue/chroma) przed i po
  obróbce oraz progi, które zadziałały — z zadania (`nightlab skin --job OUT`, na
  podstawie `report.json`) albo z samych zdjęć (`nightlab skin ZDJĘCIE...`). Raport
  przechowuje pomiar, cel i korekcje (`skin_guard`).
- **Jak właściciel ma skalibrować (proponowany przebieg):**
  1. Przejechać `family-*`, `skin-*` (w tym czarno-białe `skin-05`) z
     `nightlab skin --job OUT` i wypisać wiersze, w których `natural` = `no`.
  2. Popatrzeć te same twarze na zdjęciach (przez `nightlab compare` albo bezpośrednio) i
     zaznaczyć, które z nich **naprawdę** wyglądają pomarańczowo.
  3. Jeśli pomiar jest zaniżony (twarz wygląda pomarańczowo, a `natural` = `yes`), obniżyć
     `chroma_max` w tabeli `[skin]`; jeśli pomiar jest zawyżony (skóra wygląda naturalnie,
     a `natural` = `no`), podnieść `chroma_max` albo `orange_span`.
  4. Powtórzyć i porównać te same zdjęcia (`nightlab compare`).
- **Co właściciel ma sprawdzić:** czy dla `family-*` i `skin-*` pomiar zgadza się z
  oczami; konkretnie: czy czarno-białe `skin-05` nie dostaje koloru i czy twarz w cieniu
  (`skin-*`) nie jest uznana za pomarańczową.

### #17 Porównania przed/po — zrobione

- **`nightlab compare --job OUT -o DIR`** pisze `index.html` i małe JPEG-i każdego zdjęcia
  (oryginał, wynik i obie strony obok siebie). Strona pokazuje, co narzędzia zrobiły
  (odczytane z `report.json`: wzmocnienie ekspozycji, korekcja obiektywu i jej profil,
  parametry modelu, strażnik skóry i jego pomiary), wyniki, podpowiedzi, metadane
  oryginału i zdjęcia odrzucone wraz z powodem. Strona jest statyczna: bez sieci, bez
  skryptów, nic nie jest wysyłane.
- **Interaktywna strona przeglądu** (opisana w punkcie 4 raportu) — patrz niżej.

### #18 Testy na prawdziwych modelach i automatyczny test akceptacyjny — zrobione

- **Testy z prawdziwymi modelami** (`tests/integration/test_real_models.py`): detektor
  twarzy, model punktów charakterystycznych i model blendshape'ów — uruchamiane, gdy
  modele są pobrane (`nightlab models download yunet face-landmarks face-blendshapes`).
  Testy sprawdzają kontrakt modeli (detektor nie znajduje twarzy w szumie, model
  odpowiada 478 punktami, model blendshape'ów odpowiada 52 wartościami).
- **Automatyczny test akceptacyjny** (`tests/integration/test_acceptance.py`): cały
  domyślny potok na zestawie testowym stacjonarki, sprawdzony względem `expect.toml`
  leżącego obok zdjęć (`keep` / `reject` / `any`, opcjonalnie fragment powodu). Plik
  oczekiwań zostaje przy zdjęciach, więc **żadna nazwa zdjęcia nie trafia do
  repozytorium**. Uruchomienie:
  ```bash
  NIGHTLAB_TEST_SET=~/nightlab-testset pytest tests/integration/test_acceptance.py
  ```
  (`NIGHTLAB_TEST_EXPECT` wskazuje plik oczekiwań, `NIGHTLAB_TEST_CONFIG` — inny potok).
- **Co właściciel ma sprawdzić:** napisać `expect.toml` dla zestawu testowego i uruchomić
  test; wynik mówi, które zdjęcia zachowały się inaczej, niż oczekiwano.

### #19 `ubatch` dla llama-server — zrobione

- **Co zmieniłem:** w tabeli `[vlm]` jest nowa opcja `ubatch` — fizyczny rozmiar partii
  serwera (`ubatch` llama-server). Mniejsza partia ułatwia przetrwanie zawieszającego się
  GPU. Zanim serwer wystartuje, nightlab pyta go o jego opcje (`--help`), więc starsza
  kompilacja, która zna tylko inne opcje, jest startowana **bez** `ubatch` (z ostrzeżeniem),
  a nie odmawia startu.
- **Co właściciel ma sprawdzić:** gdyby GPU znów się zawiesił, ustawić `ubatch = 64` (albo
  32) w `[vlm]` i sprawdzić, czy przebieg przechodzi. Można sprawdzić, czy opcja w ogóle
  przeszła: `nightlab run -v` pokaże argumenty serwera (albo ostrzeżenie, gdy budowa nie
  zna tej opcji).

---

## 3. Testy

- `pytest` — 1798 przechodzą, 2 pomijane (realne modele / zestaw testowy — wymagają
  pobranych modeli i `NIGHTLAB_TEST_SET`), 1 nie przechodzi **w tym kontenerze**:
  `test_real_lensfun_database_with_common_gear` (brak `libglib-2.0.so.0` dla
  `lensfunpy`). Na stacjonarce, gdzie jest baza lensfun, test powinien przejść — proszę o
  uruchomienie pełnego zestawu.
- Jeden test (`test_interrupt_kills_the_whole_process_group_and_reraises`) bywa
  niestabilny pod obciążeniem — sprawdzony na czystym drzewie: to nie jest regresja.
  **Naprawiony w tej rundzie** (`274c698`): sygnał jest asynchroniczny, a test sprawdzał
  proces zaraz po nim, zanim zniknął. Teraz czeka na koniec (do 5 s); sam kod —
  „cała grupa procesów dostaje SIGKILL” — był i jest poprawny.
- `ruff check`, `ruff format --check`, `mypy src` (strict) — przechodzą.
- Testy syntetyczne: skóra (pomarańczowa, naturalna, czarno-biała, maska na włosy),
  horyzont, ostrość, ciemne zdjęcie, duplikaty, balans bieli, korekta w iteracji, maski SAM,
  zepsuty TIFF, wznowienie, niebo w pomieszczeniu, korekcja obiektywu, pasek postępu,
  porównanie przed/po, test akceptacyjny, testy z realnymi modelami, strona przeglądu
  i decyzje właściciela.

---

## 4. Krok z udziałem człowieka: strona przeglądu

### Gdzie ingerencja człowieka ma największy sens

Proponuję **jedno miejsce: krok selekcji (`cull`) — czyli wybór zdjęć**, a nie wybór
stylu i nie kontrola skóry. Uzasadnienie:

- **Styl** (`style`) da się opisać liczbowo i da się go sprawdzić na zestawie
  (`nightlab compare` pokazuje, co narzędzia zrobiły). Wybór wariantu stylu wymagałby
  produkowania kilku wersji każdego zdjęcia — podwójnego czasu obróbki i podwójnego
  dysku, a efekt (przy stonowanym, naturalnym stylu właściciela) jest niewielki.
- **Skóra** ma już własny mechanizm: strażnik mierzy, koryguje i zapisuje pomiary, a
  `nightlab skin` pozwala skalibrować progi na prawdziwych twarzach. Ręczne „poprawianie”
  skóry przy każdym zdjęciu byłoby tysiącznym przeskakiwaniem między progami, a nie
  korektą.
- **Selekcja** jest jedynym miejscem, gdzie automat naprawdę nie ma pewności (blur,
  duplikaty, serie, zamknięte oczy, „dobre ujęcie czy nie”) i gdzie decyzja właściciela
  jest najtańsza: zdjęcie albo zostaje, albo odchodzi.

Proponuję zatem, żeby automat zrobił swoją robotę (jak dziś), a **właściciel poprawiał
tylko to, co automat odrzucił albo czego nie umiał zdecydować** — czyli dokładnie tam, gdzie
nie daje rady.

### Jak wybory wracają do procesu

Realizacja jest już w kodzie (`nightlab review`, commit `bdd921d`):

```bash
nightlab review --job OUT [--port 8765]
```

- Serwer nasłuchuje **wyłącznie na `127.0.0.1`**, strona to czysty HTML bez skryptów —
  zdjęcia rodzinne nie wychodzą z maszyny. Otwiera się w przeglądarce na stacjonarce.
- Dla każdego zdjęcia, które nie zostało jeszcze dostarczone, strona pokazuje mały
  podgląd, to co sędziowie o nim powiedzieli (powód, wyniki) i trzy przyciski:
  **keep** (zostaw), **reject** (odrzuć), **undo** (cofnij decyzję).
- Każde kliknięcie **od razu** zapisuje się w `OUT/.nightlab/selection.json`
  (atomowo). Plik zawiera tylko nazwę zdjęcia i wybór — żadnych danych prywatnych poza
  nazwą pliku, która i tak jest w katalogu zadania.
- **Następny przebieg** (`nightlab run`) czyta plik i stosuje decyzje:
  - *keep* — zdjęcie idzie dalej; jeśli judge je odrzucił, odrzucenie jest cofane, a
    zdjęcie wstawiane do folderu kroku selekcji, żeby nie było oceniane drugi raz;
  - *reject* — zdjęcie jest odrzucane tak jak przez judge, z powodem „the owner rejected it
    in the review” w raporcie;
  - *undo* — decyzja jest zapomniana, decyzję znów podejmuje automat.
- Blokada zadania jest trzymana **tylko na czas zapisu decyzji**, więc przebieg może
  działać, kiedy strona jest otwarta.
- Zdjęcia już dostarczone nie są pokazywane (decyzja o nich zapadła); do ich obejrzenia
  służy `nightlab compare` (przed/po, z parametrami).

Co pozostaje do zrobienia w kolejnych rundach (świadomie odłożone, bo to wymaga pracy
nad interfejsem, nie tylko nad logiką):

1. **Grupowanie serii i duplikatów** na stronie (kilka klatek jednego ujęcia obok siebie,
   z zaznaczeniem, którą wybrał automat) — tak, jak opisuje zgłoszenie #17.
2. **Warianty stylu** — dopiero gdy pojawi się realna potrzeba; wymagałoby produkcji dwóch
   wersji każdego zdjęcia.
3. **Wybór jednorazowy przed obróbką** (teraz strona pokazuje zdjęcia, które nie zostały
   jeszcze dostarczone; zdjęcia zachowane przez automat są już gotowe). Pełna wersja
   wymagałaby uruchamiania selekcji jako osobnego kroku przed `develop`.

---

## 5. Co właściciel ma sprawdzić na prawdziwych zdjęciach

Krótka lista, punkt po punkcie (szczegóły przy każdym zgłoszeniu powyżej):

1. **Skóra pomarańczowa** — te same zdjęcia, które wcześniej wychodziły nienaturalnie
   pomarańczowo: `nightlab compare` (przed/po) i `nightlab skin --job OUT` (pomiary i
   progi, które zadziałały).
2. **Skóra w ciepłym świetle wewnętrznym** — czy strażnik koryguje, a nie tylko hamuje.
3. **Czarno-białe `skin-05`** — czy nadal bez koloru.
4. **Włosy i tło wokół twarzy** — czy maska korekcji nie zabarwia ich (maska obejmująca
   nie-skórę).
5. **`level-01`, `level-02`, `raw-03`** — horyzont i obrót.
6. **`land-05`, `blur-03`, `raw-10`, `blur-01`** — nowy wynik ostrości: co zostaje, co
   odchodzi.
7. **Ciemne zdjęcia** — powód odrzucenia ma dotyczyć ekspozycji, nie ostrości.
8. **Serie i duplikaty** — w `_rejected/` ma leżeć gorsza kopia.
9. **`eyes-03` i zdjęcie grupowe** — śmiech i zamknięte oczy.
10. **`raw-01`, `raw-05`** — korekcja obiektywu: `lens_correction`, `lens_profile`
    (albo `lens_correction_reason` i podpowiedź, co zrobić).
11. **Zdjęcia wnętrz z oknami** — czy nie zostały „wybielone” przez maskę nieba.
12. **`report.json`** — `last_run.vlm.problems` (chińskie tokeny), `coverage` i
    `sam_coverage` (maski), `white_balance.measured_cast` (balans bieli), `skin_guard`
    (pomiar skóry), `applied` (co zrobiły narzędzia) — czy wszystko jest sensowne.
13. **Pasek postępu** — czy czas do końca jest realny.
14. **Test akceptacyjny** — `expect.toml` dla zestawu testowego i uruchomienie
    `NIGHTLAB_TEST_SET=... pytest tests/integration/test_acceptance.py`.
15. **Strona przeglądu** — `nightlab review --job OUT`: czy wygodnie się klika, czy widać
    powody odrzucenia i czy następny przebieg idzie zgodnie z decyzją.
16. **`ubatch`** — tylko jeśli GPU znów zacznie się zawieszać: `ubatch = 64` w `[vlm]`.

## 6. Propozycje (do decyzji właściciela, nie wdrożone)

- **Baza lensfun**: aktualizacja (`lensfun-update-data`) i własny profil dla
  `E PZ 16-50mm F3.5-5.6 OSS II` — potrzebna baza lensfun w kontenerze, której tu nie ma.
- **Testy na realnych modelach**: `onnxruntime` jest w venv tego kontenera tylko dlatego,
  że potrzebował go nowy test integracyjny; na stacjonarce modele liczą się na CPU
  (ROCm nie wspiera Polaris), a GGUF-y idą na GPU przez Vulkan — obecny zestaw jest
  zgodny z tym sprzętem, więc nie zmieniałem modeli ani programów.
- **Kolejne kroki** (następne rundy): grupowanie serii na stronie przeglądu, osobny krok
  selekcji przed obróbką, warianty stylu.

KONIEC
