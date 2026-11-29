"""Genogram notation strings (add-genogram-style)."""

STRINGS = {
    # --- Person: deceased flag + gender identity ---
    "deceased":                {"en": "Deceased", "hu": "Elhunyt"},
    "deceased_tip":            {"en": "Mark as deceased when the date of death is unknown. "
                                      "Ticked automatically while a death date is filled in.",
                                "hu": "Elhunytnak jelöli, ha a halálozás dátuma nem ismert. "
                                      "Kitöltött halálozási dátumnál automatikusan be van jelölve."},
    "gender_identity":         {"en": "Gender identity", "hu": "Nemi identitás"},
    "gender_identity_none":    {"en": "Same as gender", "hu": "A nem szerint"},
    "gi_trans_male":           {"en": "Trans man", "hu": "Transz férfi"},
    "gi_trans_female":         {"en": "Trans woman", "hu": "Transz nő"},
    "gi_nonbinary":            {"en": "Non-binary", "hu": "Nem bináris"},
    "gi_intersex":             {"en": "Intersex", "hu": "Interszex"},
    "gi_other":                {"en": "Other", "hu": "Egyéb"},

    # --- Couple status (18) ---
    "couple_status":           {"en": "Relationship type", "hu": "Kapcsolat típusa"},
    "cs_default":              {"en": "Married (default)", "hu": "Házasság (alapértelmezett)"},
    "cs_dating":               {"en": "Dating", "hu": "Randevúzás"},
    "cs_cohabiting":           {"en": "Cohabiting", "hu": "Együttélés"},
    "cs_engaged":              {"en": "Engaged", "hu": "Jegyesség"},
    "cs_married":              {"en": "Married", "hu": "Házasság"},
    "cs_partnership":          {"en": "Committed partnership", "hu": "Élettárs"},
    "cs_unknown":              {"en": "Unknown", "hu": "Ismeretlen"},
    "cs_separated_physical":   {"en": "Physical separation", "hu": "Fizikai különválás"},
    "cs_separated_legal":      {"en": "Legal separation", "hu": "Jogi különválás"},
    "cs_divorced":             {"en": "Divorced", "hu": "Válás"},
    "cs_remarried":            {"en": "Remarried", "hu": "Újraházasodott"},
    "cs_annulled":             {"en": "Annulled", "hu": "Érvénytelenítés"},
    "cs_widowed":              {"en": "Widowed", "hu": "Özvegy"},
    "cs_affair":               {"en": "Affair", "hu": "Viszony"},
    "cs_affair_separated":     {"en": "Affair / separation", "hu": "Viszony / különválás"},
    "cs_affair_ended":         {"en": "Affair / ended", "hu": "Viszony / válás"},
    "cs_affair_married":       {"en": "Affair / married", "hu": "Viszony / házas"},
    "cs_one_night":            {"en": "One-night stand", "hu": "Egyéjszakás kaland"},
    "cs_rape":                 {"en": "Rape", "hu": "Erőszak (nemi)"},

    # --- Parent-child kind (7) ---
    "parent_kind":             {"en": "Parent–child type", "hu": "Szülő–gyermek típus"},
    "pk_default":              {"en": "Biological (default)", "hu": "Biológiai (alapértelmezett)"},
    "pk_biological":           {"en": "Biological", "hu": "Biológiai"},
    "pk_adopted":              {"en": "Adopted", "hu": "Örökbe fogadott"},
    "pk_foster":               {"en": "Foster", "hu": "Nevelt"},
    "pk_step":                 {"en": "Step", "hu": "Mostoha"},
    "pk_surrogate":            {"en": "Surrogate", "hu": "Béranya"},
    "pk_sperm_donor":          {"en": "Sperm donor", "hu": "Spermadonor"},
    "pk_egg_donor":            {"en": "Egg donor", "hu": "Petesejt-donor"},

    # Overrides the older hint (s01): double-click now edits any relationship.
    "ft_marriage_edit_hint":   {"en": "Tip: double-click a relationship to edit its details "
                                      "(marriage data, relationship type, order).",
                                "hu": "Tipp: kattints duplán egy kapcsolatra a részletei "
                                      "szerkesztéséhez (házassági adatok, típus, sorszám)."},

    # --- Marriage order ---
    "marriage_order":          {"en": "Marriage order", "hu": "Házassági sorszám"},
    "marriage_order_for":      {"en": "{name}: marriage no.", "hu": "{name}: hányadik házasság"},
    "marriage_order_derived":  {"en": "derived: {n}", "hu": "kikövetkeztetett: {n}"},
    "marriage_order_manual":   {"en": "manual", "hu": "kézi"},
    "marriage_order_none":     {"en": "—", "hu": "—"},
    "marriage_order_fill":     {"en": "Fill in", "hu": "Kitölt"},
    "marriage_order_fill_tip": {"en": "Store the derived order as a manual value",
                                "hu": "A kikövetkeztetett sorszám mentése kézi értékként"},

    # --- Tree display options ---
    "ft_style":                {"en": "Style:", "hu": "Stílus:"},
    "ft_style_boxes":          {"en": "Boxes", "hu": "Dobozok"},
    "ft_style_genogram":       {"en": "Genogram", "hu": "Genogram"},
    "ft_show_gender_identity": {"en": "Gender identity", "hu": "Nemi identitás"},
    "ft_show_gender_identity_tip": {"en": "Draw genogram symbols by gender identity",
                                    "hu": "Genogram-szimbólum a nemi identitás szerint"},
    "ft_show_pets":            {"en": "Pets", "hu": "Háziállatok"},
    "ft_show_pets_tip":        {"en": "Show pets beside their owners",
                                "hu": "Háziállatok megjelenítése a gazdájuk mellett"},
    "ft_set_index_person":     {"en": "Set as index person", "hu": "Beállítás indexszemélynek"},
    "ft_reset_index_person":   {"en": "Reset index person to root",
                                "hu": "Indexszemély visszaállítása a gyökérre"},

    # --- Pets (object editor) ---
    "pet_is_pet":              {"en": "Pet", "hu": "Háziállat"},
    "pet_species":             {"en": "Species", "hu": "Faj"},
    "pet_species_placeholder": {"en": "e.g. dog", "hu": "pl. kutya"},
    "pet_sex":                 {"en": "Sex", "hu": "Nem"},
    "pet_sex_none":            {"en": "Not set", "hu": "Nincs megadva"},
    "pet_sex_male":            {"en": "Male", "hu": "Hím"},
    "pet_sex_female":          {"en": "Female", "hu": "Nőstény"},
    "pet_sex_unknown":         {"en": "Unknown", "hu": "Ismeretlen"},
    "pet_birth_date":          {"en": "Born", "hu": "Született"},
    "pet_death_date":          {"en": "Died", "hu": "Elpusztult"},
    "pet_unmark_title":        {"en": "Remove pet data", "hu": "Háziállat-adatok törlése"},
    "pet_unmark_confirm":      {"en": "Remove the pet data (species, sex, dates) of this object? "
                                      "The object itself is kept.",
                                "hu": "Törlöd az objektum háziállat-adatait (faj, nem, dátumok)? "
                                      "Maga az objektum megmarad."},
}
