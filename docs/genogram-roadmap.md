# Genogram ütemterv (5)–(7)

Állapot: **a feltárás kész, a döntések megszülettek (2026-11-29)**. Mind az
(5)–(8) lépés OpenSpec change-ként elkészült: `add-genogram-style`,
`add-genogram-emotional-lines`, `add-genogram-health-markings`,
`add-genogram-family-context` (`openspec/changes/`). Javasolt sorrend: (5) → (6) → (7) → (8).

Előzmények: az (0)–(4) már OpenSpec change-ként létezik:
`refactor-family-tree-view-package`, `add-dynamic-person-fields`,
`add-db-change-notification`, `add-tree-studio-app`,
`add-family-tree-friend-lines`.

Források a jelölésekhez (feldolgozva, lásd a „Jelölés-katalógus” részt):
- `docs/genogram-jelmagyarazat.pdf` (egyoldalas jelmagyarázat színekkel)
- `docs/genogram-szimbolumok.pdf` (4 oldalas referenciatáblázat leírásokkal)
- `docs/genogram-teljes-kezikonyv.pdf` (nincs feldolgozva, nem szükséges)
- Alap: McGoldrick–Gerson–Petry: *Genograms: Assessment and Treatment* (4. kiad.),
  a GenogramAI bővítéseivel. A katalógusban csak a jelölés nevét és a rajz
  szerkezetét vesszük át, a forrás szövegét nem.

## Függőségek

```
 (0) refactor ----+
 (1) mezok -------+--> (3) Tree Studio --> (4) barat-vonalak
 (2) valtozasjelz-+
 (0) ------------------> (5) genogram stilus + szemely/par/szulo-gyerek tipusok
                          |      (Tree Studio nelkul is mehet a Face-Localba)
                          +--> (6) erzelmi vonalak + ismeros-kapcsolatok
                          +--> (7) egeszsegugyi jelolesek
                          +--> (8) szuletesi esemenyek, ikrek,
                                   kulturalis hatter, haztartas
 objektumok (meglevo) + (5) --> haziallat a fan (az (5) resze)
 (7) + (8): a szimbolum kitoltesi retegei egymasra kerulnek (lasd (8))
```

## Alapelv: egy kódbázis, két app

A Face-Local fa-fül és a Tree Studio ugyanazt a `app/ui/widgets/family_tree/`
csomagot és ugyanazt a `TreeViewState`-et (`services/tree_view_service.py`)
használja. Minden új réteg és kapcsoló **mindkét helyen** elérhető. Csak a
szerkesztési kényelem (pl. drag & drop) lehet Tree Studio-specifikus, a rajz
és az adat nem.

## Adatmodell-vázlat (összesítő)

```
  persons
    + is_deceased      bool      (death_date kitöltve -> automatikusan igaz)
    + gender_identity  str NULL  (kötött lista, lásd lent; NULL = gender szerint)

  relationships (meglévő: Spouse / ParentChild)
    + couple_status    str NULL  (Spouse; NULL = házas, mai viselkedés)
    + parent_kind      str NULL  (ParentChild; NULL = biológiai)
    + order_a, order_b int NULL  (Spouse; kézi házassági sorszám személyenként)

  emotional_links          (új tábla, (6))
    id, person_a_id, person_b_id, subtype, start_date?, end_date?, note?
    -- több sor is lehet ugyanarra a párra (időbeli változás)
    -- irányított altípusnál a -> b, a nyíl b-re mutat (aki elszenvedi)

  acquaintance_contexts    (új katalógus, (6); kötött, bővíthető)
    code, name_en, name_hu, sort_order, is_builtin
  acquaintance_links       (új tábla, (6))
    person_a_id, person_b_id, context_code NULL, start_date?, end_date?, note?
    -- kulcs: (a, b, context); egy párnak több kontextusa is lehet

  health_conditions        (új katalógus, (7); kötött, bővíthető)
    code, name_en, name_hu, color, area (illness | substance), sort_order, is_builtin
  person_conditions        (új kapcsolótábla, (7))
    person_id, condition_code, status (active | suspected | remission),
    onset_date?, note?

  tagged_objects           (NEM változik)
     ^ PK = FK
  pets                     (új tábla, (5))
    object_id PK/FK, species?, sex (male | female | unknown)?,
    birth_date?, death_date?
  object_person_links      (meglévő; a gazda = owner / family szerep)

  pregnancies              (új tábla, (8))
    id, mother_id?, father_id?, outcome, event_date?, sex?,
    gestation_weeks?, person_id?, note?
    -- outcome: pregnancy | miscarriage | abortion | stillbirth

  twin_sets                (új tábla, (8))
    id, kind (fraternal | identical | unknown)
  twin_members
    twin_set_id, person_id   -- kulcs: (set, person); egy személy max. 1 setben

  cultural_backgrounds     (új katalógus, (8); felhasználói jelentés)
    id, name, pattern (9 mintából), color, sort_order
  person_backgrounds       (új kapcsolótábla, (8))
    person_id, background_id   -- kulcs: (person, background)

  households               (új tábla, (8))
    id, name?, place_id?, start_date?, end_date?, note?
  household_members
    household_id, person_id, start_date?, end_date?
```

Minden új oszlop nullázható, NULL = a mai viselkedés. Az új táblák a meglévő
`change_log` figyelésébe is bekerülnek ((2)), hogy a két app lássa egymás
írásait.

## Jelölés-katalógus (a PDF-ek alapján)

### Személyek (9 alakzat)

| Kód | Alakzat |
|---|---|
| `male` | négyzet |
| `female` | kör |
| `trans_male` | négyzet, benne kis kör |
| `trans_female` | kör, benne kis négyzet |
| `nonbinary` | ív: lekerekített tető, egyenes alj |
| `intersex` | kör függőleges vonallal |
| `unknown` | rombusz |
| `other` | rombusz kérdőjellel |
| `pet` | pontozott körvonalú rombusz, pontozott vonal a gazdához |

Életállapot: elhunyt = X az alakzaton. Ha a halálozási életkor az alakzatba
kerül, az X sarokjelekké zsugorodik. Index személy = külső (színes) gyűrű.

Születési események ((8)): terhesség = a szülők vonaláról lelógó háromszög;
vetélés = kis telt kör rövid vonal végén; abortusz = kis X; halvaszületés =
fél méretű alakzat X-szel. Ikrek: kétpetéjű = két gyermekvonal egy pontból;
egypetéjű = ugyanez, a két vonal rövid vízszintes vonallal összekötve.

### Pár-vonalak (18 típus) → `couple_status`

- Elköteleződés: `dating` (vékony szaggatott), `cohabiting` (szaggatott),
  `engaged` (pontozott), `married` (folytonos, **NULL alapérték**),
  `partnership` (élettárs, vastag folytonos), `unknown` (szürke pontozott + ?).
- Felbomlás: `separated_physical` (szaggatott + /), `separated_legal`
  (folytonos + /), `divorced` (//), `remarried` (// fordított áthúzással),
  `annulled` (// + X), `widowed` (X a vonalon).
- Körülmények (rózsaszín): `affair` (szaggatott), `affair_separated` (+ /),
  `affair_ended` (+ //), `affair_married` (házassági vonal + rózsaszín
  szaggatott mellette), `one_night` (ritka pontok), `rape` (piros vonal + X).

Konvenció: a korábbi kapcsolat balra kerül a későbbitől. Ez a házassági
sorszámot használja (lásd (5)).

### Szülő–gyermek (7 típus) → `parent_kind`

`biological` (folytonos, **NULL alapérték**), `adopted` (folytonos +
pontozott egymás mellett), `foster` (pontozott), `step` (pont-vonal),
`surrogate` (szaggatott, „S” címke), `sperm_donor` („SD”), `egg_donor` („ED”).

### Érzelmi vonalak (6 csoport)

A forrás „39 típust” ír, a felsorolás 40 elemet tartalmaz. Mind bekerül.
A **szabványos** csoport legyen a választó tetején („gyakori”). A `→` jelű
típusok irányítottak.

- **Szabványos (14):** kapcsolódó, szoros, összefonódott, távolságtartó,
  ellenséges, szoros és ellenséges, érzelmi bántalmazás →, fizikai
  bántalmazás →, szexuális bántalmazás →, ráfókuszál →, negatívan
  ráfókuszál →, gondoskodó →, elszakadt, helyreállt.
- **Bővített (2):** közömbös, sosem találkoztak.
- **Pozitív (6):** harmónia, barátság, szeretet, szerelmes, kötődés,
  limerencia →.
- **Ellenségesség és erőszak (10):** konfliktusos, gyűlölet, bizalmatlanság,
  távolságtartó és ellenséges, összefonódott és konfliktusos, összefonódott és
  ellenséges, erőszak, távolságtartó és erőszakos, szoros és erőszakos,
  összefonódott és erőszakos.
- **Bántalmazás és kontroll (5):** bántalmazás →, fizikai elhanyagolás →,
  érzelmi elhanyagolás →, manipulatív →, kontrolláló →.
- **Figyelem (3):** féltékeny →, rajongó / csodáló →, befolyás →.

A rajzhoz szükséges építőelemek (a katalógus adatai, nem külön függvények):
vonalszám (1–3), minta (folytonos / szaggatott / pontozott), szín (kék / piros /
zöld / szürke / fekete), cikkcakk (sűrűség, teli / üres), nyílhegy (nyitott /
teli / dupla), középjelölő (kör, dupla kör, körsor, X, |-|, rombusz, négyzet X-szel),
áthúzások sorozata.

### Egészségügyi állapotok (22 kategória)

Minden állapot kap egy saját színt és egy területet (`illness` = bal fél,
`substance` = alsó fél). A kezdő katalógus (`is_builtin`):

| Kód | HU | Terület | Szín |
|---|---|---|---|
| `cardiac` | Szív/kardiológiai | illness | piros |
| `cancer` | Rák | illness | lila |
| `diabetes` | Cukorbetegség | illness | zöld |
| `mental_health` | Mentális egészség | illness | kék |
| `substance` | Szerhasználat | substance | narancs |
| `alcohol` | Alkohol | substance | barna |
| `neurological` | Neurológiai | illness | cián |
| `respiratory` | Légzőszervi | illness | világoszöld |
| `autoimmune` | Autoimmun | illness | rózsaszín |
| `genetic` | Genetikai | illness | ibolya |
| `reproductive` | Reproduktív | illness | borostyán |
| `anxiety` | Szorongás | illness | türkiz |
| `bipolar` | Bipoláris | illness | égkék |
| `depression` | Depresszió | illness | indigó |
| `ptsd` | PTSD | illness | levendula |
| `other` | Egyéb | illness | szürke |
| `ocd` | OCD | illness | magenta |
| `adhd` | ADHD | illness | világos narancs |
| `eating_disorder` | Evészavar | illness | karmin |
| `schizophrenia` | Skizofrénia | illness | sötétlila |
| `trauma` | Trauma | illness | sötétpiros |
| `learning_disorder` | Tanulási zavar | illness | sötét türkiz |

A pontos színkódokat a megvalósításkor a jelmagyarázat-PDF-ből kell
leolvasni, és ellenőrizni kell, hogy világos és sötét háttéren is
megkülönböztethetők-e.

Rajzstílusok (nézetenként váltható):
- **Klasszikus (alapértelmezett):** betegség = bal fél, szerhasználat = alsó
  fél, mindkettő = háromnegyed. Feltételezett = ugyanaz a terület csíkozva.
  Remisszió = bal alsó negyed + függőleges vonal. Felépülés a szerhasználatból
  = bal alsó negyed + vízszintes vonal.
- **Negyedek:** állapotonként egy saroknegyed a saját színével, legfeljebb 4.

### Kulturális háttér (9 minta)

Vízszintes, függőleges, átlós jobbra, átlós balra, rács, pontok, hullámok,
fonat, sakktábla. A minta + szín a személy alakzatában jelenik meg, a
jelentését a felhasználó adja meg (a jelmagyarázatban). → (8)

### Egyéb kontextus

- Vallás, végzettség, társadalmi osztály, lakóhely: feliratként jelennek meg,
  nem külön szimbólumként. Ezt a dinamikus mezők ((1)) és a szimbólum alatti
  mezőkiválasztás már lefedi; nem kell új modell.
- Háztartás = az együtt élők köré rajzolt keret. → (8)

## (5) Genogram stílus + személy-, pár- és szülő–gyermek típusok

> OpenSpec change: `add-genogram-style` (megvalósítva 2026-11-29).

**Cél:** a dobozos/fényképes fa mellett egy második renderstílus, a tömör
genogram-szimbólumok, a meglévő adatokból.

- Renderstílus-váltás a nézetben (`TreeViewState.style = "boxes" | "genogram"`),
  mindkét appban. A `family_tree/` csomagban a `node_box.py` mellé
  `node_symbol.py` kerül.
- A név és a választott mezők a szimbólum **alatt** jelennek meg; a
  generációnkénti magasság a legmagasabb szövegblokkhoz igazodik.
- Export (PNG/JPG/SVG) mindkét stílusban.

**Döntések:**

- **Gender:** a `persons.gender` (`male`/`female`) marad, és alapból ebből jön
  a szimbólum. Új `gender_identity` mező, **kötött listából** (`trans_male`,
  `trans_female`, `nonbinary`, `intersex`, `other`, NULL = a gender szerint).
  Nézetenként kapcsolható, hogy megjelenjen-e a szimbólumon
  (`TreeViewState.show_gender_identity`, **alapból ki**). Kikapcsolva a
  szimbólum mindig a bináris `gender`-ből jön.
- **Elhunyt:** új `persons.is_deceased`. Elhunytnak az számít, akinél a mező
  igaz, **vagy** ki van töltve a `death_date`. A szerkesztőben ilyenkor a
  jelölőnégyzet automatikusan bepipálva és szürkén jelenik meg. Ha ismert a
  születési és a halálozási év, a halálozási életkor az alakzatba írható
  (sarokjelekké zsugorodó X).
- **Index személy:** `TreeViewState.index_person_id`, alapból a nézet gyökere,
  de a nézetben (helyi menüből) bármelyik látható személyre átállítható.
  Mentett nézettel együtt tárolódik. Mindkét stílusban látszik (dobozban
  vastag keretként).
- **Többes házasság sorrendje:** személyenként értelmezett, mert ugyanaz a
  házasság lehet az egyik félnek az 1., a másiknak a 2. Ezért két oszlop
  kell: `order_a`, `order_b`. A tényleges sorszám kiszámítása:
  1. kézi érték, ha van;
  2. különben a `start_date` szerinti sorrend az adott személy házasságai között;
  3. különben a családi kód `Hn` része (pl. `G1H2` → a G1 2. házastársa).
     Ez csak a kódot hordozó vér szerinti rokon oldaláról ad sorszámot.
  A szerkesztő a kikövetkeztetett értéket javaslatként mutatja, egy
  „kitölt” gombbal. A rajzon a korábbi kapcsolat kerül balra.
- **Pár-vonal:** `relationships.couple_status`, a 18 típus a katalógusból.
  A meglévő `start_date`/`end_date` címkeként jelenik meg.
- **Szülő–gyermek:** `relationships.parent_kind`, a 7 típus a katalógusból.
- **Háziállat:** a `tagged_objects` **nem kap új mezőt**. Új `pets` tábla,
  amelynek elsődleges kulcsa a `tagged_objects.id`-ra mutat: `species`,
  `sex` (`male`/`female`/`unknown`), `birth_date`, `death_date`. Egy objektum
  attól háziállat, hogy van `pets` sora. A gazdát a meglévő
  `object_person_links` adja (`owner` / `family` szerep). A fán pontozott
  rombuszként jelenik meg, pontozott vonallal a gazdához; a nézetben
  kapcsolható (`show_pets`). Elhullás → X, mint a személyeknél.
- **Objektum–személy kapcsolat általában:** ez már ma is létezik
  (`ObjectPersonLink`, szerepekkel). A fán most csak a háziállat jelenik meg;
  más objektumok (pl. hajó, ház) fán való megjelenítése későbbi bővítés.
- Szerkesztés: a `FamilyTreeEditorDialog` és a személyszerkesztő bővítése;
  háziállat-adatok az objektum-szerkesztőben („Háziállat” jelölő →
  `pets` sor létrehozása/törlése).
- Migráció: nullázható oszlopok + új `pets` tábla; NULL = mai viselkedés.

## (6) Érzelmi vonalak + ismerős-kapcsolatok

> OpenSpec change: `add-genogram-emotional-lines` (megvalósítva 2026-12-01).

**Cél:** a genogram érzelmi rétege, és a „barát” fogalom szétválasztása két
tengelyre.

**Két külön tengely:**

```
  "honnan ismerik egymast?"         "milyen a kapcsolatuk?"
  acquaintance_links.context        emotional_links.subtype
  ---------------------------       --------------------------
  barat, kollega, osztalytars,      baratsag, szoros, konfliktusos,
  bajtars, szomszed, egyeb, NULL    ellenseges, ... (40 tipus)
```

- **Ismerős (acquaintance):** a családi kód `B` jelölője ezt a tág fogalmat
  jelenti: „ahhoz a személyhez köthető ismerős”. A kódból származtatott
  vonal ((4)) `context = NULL` („nem részletezett”) ismerősként jelenik meg.
  - Explicit kapcsolat: `acquaintance_links`, kulcs `(a, b, context)`, így egy
    párnak több kontextusa is lehet (pl. osztálytárs, majd kolléga), mindegyik
    saját, nem kötelező időszakkal.
  - A kontextuslista **kötött és bővíthető** (`acquaintance_contexts`).
    Beépített elemek: barát, kolléga, osztálytárs, bajtárs, szomszéd, egyéb.
  - Kód és explicit kapcsolat duplikátum nélkül vonódik össze a rajzon.
  - Összekötéskor a fán (Tree Studio drag & drop, Face-Local helyi menü) egy
    jelölőnégyzet kérdezi meg: „Beírjam a családi kódba is?” Igen esetén egy
    `C81B`-szerű kód fűződik a meglévők mellé (a több kód már engedélyezett).
- **Érzelmi vonal:** külön `emotional_links` tábla (a `relationships`
  egyedi kulcsa párosanként csak egy sort engedne). Időszak (`start_date`,
  `end_date`) megadható, de nem kötelező; így az időbeli változás követhető.
  A „barátság” mint minőség itt van, független az ismerős-kontextustól.
- **Adatvezérelt vonalstílus-katalógus:** kód + i18n név (EN+HU) + csoport +
  rajzleírás (lásd az építőelemeket fent). Nem 40 külön rajzoló függvény.
- **Láthatóság:** mindkét appban, nézetenként kapcsolható
  (`TreeViewState`: érzelmi vonalak ki / be / csoportonként vagy típusonként
  szűrve; ismerős-vonalak ki / be). Opcionális időszűrő: csak az adott évben
  érvényes vonalak.
- Szerkesztő: kapcsolatlista személyenként, altípus-választó előnézettel,
  a „szabványos” csoport felül.
- Elrendezés: az érzelmi vonalak a layoutot nem befolyásolják. Egyenes vagy
  ívelt vonalak a családi vonalak fölött.

## (7) Egészségügyi jelölések

> OpenSpec change: `add-genogram-health-markings` (megvalósítva 2026-12-01).

**Cél:** a genogram egészségügyi rétege (kitöltés a szimbólumon).

- **Kötött, bővíthető katalógus:** `health_conditions`, a 22 beépített
  kategóriával (lásd fent). A felhasználó újat vehet fel, és maga dönti el,
  hogy a betegségi vagy a szerhasználati területre kerüljön.
- **Kapcsolótábla:** `person_conditions` (`status`: aktív / feltételezett /
  remisszió-felépülés, `onset_date` nem kötelező, `note`).
- Rajz: klasszikus vagy negyedek stílus, nézetenként váltható.
- **Jelmagyarázat:** automatikusan generálódik a ténylegesen használt
  jelölésekből (alakzatok, vonalak, állapotok). Exportnál kapcsolható, hogy
  belekerül-e.
- **Adatvédelem:** az egészségügyi adat érzékeny. A réteg alapból ki van
  kapcsolva, exportnál külön kapcsoló van („egészségügyi jelölések
  kihagyása”), és a JSON nézet-exportban sem szerepel alapból.

## (8) Születési események, ikrek, kulturális háttér, háztartás

> OpenSpec change: `add-genogram-family-context` (megvalósítva 2026-12-01).

**Cél:** a genogram fennmaradó jelölései, hogy a teljes jelmagyarázat
használható legyen.

### Terhesség, vetélés, abortusz, halvaszületés

- **Külön `pregnancies` tábla, nem `persons` sor.** A `persons` táblát az
  arcfelismerés is használja (személylista, klaszterek, keresés); egy vetélés
  vagy abortusz ott zaj lenne, és érzékeny adat.
- `outcome`: `pregnancy` (folyamatban) | `miscarriage` | `abortion` |
  `stillbirth`. Szülők: `mother_id` / `father_id` (bármelyik hiányozhat).
  `event_date`, `sex` (ha ismert), `gestation_weeks`, `note`, mind nem kötelező.
- Halvaszületésnél, ha a családnak van neve / fényképe (pl. sírkő), a sor egy
  meglévő személyre is hivatkozhat (`person_id`). Ilyenkor a személy
  szimbóluma fél méretben, X-szel rajzolódik, és a `pregnancies` sor nem kap
  külön jelet.
- Rajz: a szülők pár-vonaláról (egyszülős esetben a szülőről) ágazik le, a
  testvérek közé **időrendben** illesztve (`event_date`; ha nincs, a sor
  végére). A layoutban kis méretű csomópont, a generációs magasságot nem növeli.
- Nézet: `show_pregnancies` kapcsoló, **alapból ki** (érzékeny adat).
- Export (PNG/JPG/SVG és JSON nézet-export): külön ki/be kapcsoló
  („születési események exportálása”), **alapból ki**, a nézet beállításától
  függetlenül. Így a képernyőn látható réteg sem kerül véletlenül a megosztott
  fájlba.

### Ikrek

- `twin_sets` + `twin_members` tábla: `kind` = `fraternal` | `identical` |
  `unknown`; egy készletben 2 vagy több személy (hármasikrek is).
- Feltétel: a tagoknak legalább egy közös szülője van. A szerkesztő ezt
  ellenőrzi, de mentést nem tilt (a (1) puha validációjához hasonlóan).
- **Javaslat a felismeréshez:** ha két testvér születési dátuma pontosan
  egyezik, a szerkesztő felajánlja az ikerkészlet létrehozását (nem
  automatikus).
- Rajz: a tagok szomszédosak a testvérsorban, a gyermekvonaluk egy pontból
  ágazik le; egypetéjűeknél rövid összekötő vonallal. Ezt a layoutnak
  (`family_tree/geometry`) kell támogatnia: az ikrek egy blokként mozognak.

### Kulturális háttér

- `cultural_backgrounds` katalógus: a felhasználó vesz fel elemeket (név,
  minta a 9-ből, szín). Nincs beépített jelentés, mert a forrás szerint is a
  jelmagyarázat határozza meg, mit jelent az egyes minta.
- `person_backgrounds` kapcsolótábla: egy személynek több háttere is lehet
  (pl. vegyes származás). Több háttér esetén az alakzat függőlegesen
  sávokra oszlik.
- Nézet: `show_backgrounds` kapcsoló, alapból ki.

**Rétegek a szimbólumon belül** (alulról felfelé), hogy a (7) és a (8) ne
ütközzön:

```
  1. kulturalis hatter minta (halvany, a teljes alakzat)
  2. egeszsegugyi kitoltes (fel / negyed, telt szin)
  3. korvonal + gender_identity belso jel
  4. elhunyt X / sarokjelek, halalozasi eletkor
  5. index szemely gyuruje (kivul)
```

### Háztartás

- `households` + `household_members`: ki élt együtt, mettől meddig. Opcionális
  hivatkozás egy meglévő helyre (`places`). A tagságnak saját időszaka lehet
  (pl. a gyerek 18 évesen elköltözik).
- Rajz: keret az együtt élők köré. Mivel a tagok a layoutban nem mindig
  szomszédosak, a keret a tagok dobozait/szimbólumait körülvevő lekerekített
  burok. Ha a tagok több generációban szétszórva vannak, és a burok idegen
  személyeket is lefedne, a rajz vékony, szaggatott, azonos színű
  összekötővé egyszerűsödik.
- Nézet: `show_households` kapcsoló + évszűrő (csak az adott évben érvényes
  háztartások). Ugyanaz az évszűrő, mint az érzelmi vonalaknál ((6)), egy
  közös `TreeViewState.at_year` mezőben.
- Javaslat (később): háztartás-javaslat a képek helyadataiból és a közös
  lakcímből; most nem része a változásnak.

### Jelmagyarázat

A (7)-ben leírt automatikus jelmagyarázat a (8) jelöléseit is tartalmazza
(születési események, ikrek, felhasználói kulturális minták a saját
nevükkel, háztartás-keret).

## Kapcsolódó döntések az (0)–(4) feltárásból

- A (4) **csak kódból** származtat ismerőst (`C81B`, `C81B,C82B`, `C[1-9]B`).
  Az explicit ismerős-kapcsolat és az érzelmi minőség a (6)-ba tartozik.
- Személyenként rejtett/mutatott fa-adatok: a **mentett nézethez** tartoznak.
- A doboz magassága generációnként a legmagasabb tartalomhoz igazodik. A
  genogram stílusban ugyanez a szimbólum alatti szövegblokkra vonatkozik.

## Döntésnapló (2026-11-29)

| Kérdés | Döntés |
|---|---|
| Elhunyt dátum nélkül | `is_deceased` mező; dátum esetén automatikusan igaz |
| Index személy | nézetben választható, alapból a gyökér |
| Házassági sorszám | dátum → családi kód `Hn` → kézi `order_a`/`order_b` |
| Gender | bináris `gender` marad; `gender_identity` kötött listából; szimbólumon nézetenként kapcsolható, alapból ki |
| Háziállat | `pets` tábla, PK = `tagged_objects.id`; dátumok + nem |
| Objektum ↔ személy | meglévő `ObjectPersonLink`; fán most csak a háziállat |
| Érzelmi típusok | a teljes lista; a szabványos csoport elöl |
| Érzelmi időszak | megadható, nem kötelező |
| Érzelmi vonalak helye | mindkét app, nézetenként kapcsolható |
| Érzelmi tárolás | külön `emotional_links` tábla |
| Barát / ismerős | két tengely: ismerős-kontextus (`acquaintance_links`) ≠ érzelmi minőség |
| Több kontextus egy párnál | igen, kulcs `(a, b, context)` |
| Kontextuslista | kötött, bővíthető |
| Egészségügyi állapotok | katalógus + kapcsolótábla; kezdőlista a PDF-ekből (22) |
| Jelmagyarázat az exportban | kapcsolható |
| Terhesség / vetélés / abortusz / halvaszületés | bekerül, (8); külön `pregnancies` tábla, nem `persons` sor; nézetben és exportban külön kapcsoló, mindkettő alapból ki |
| Ikrek | bekerül, (8); `twin_sets` + `twin_members`; azonos születési dátumnál javaslat |
| Kulturális háttér | bekerül, (8); felhasználói katalógus, 9 minta; több háttér személyenként |
| Háztartás | bekerül, (8); `households` + időszakos tagság; burok-keret |
| Vallás, végzettség, lakóhely | dinamikus mezők ((1)) feliratként; nincs új modell |
