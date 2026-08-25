import random
from typing import List, Dict, Any
from transformers import AutoTokenizer

CONTRAST_TEMPLATES = [
    {
        "family": "instrument",
        "entity_word": "instrument",
        "early_sent": " The instrument was recovered in 1923 and is still in the collection.",
        "late_A": " The instrument is an authentic nineteenth-century violin.",
        "late_B": " The instrument is a brass astronomical sextant.",
        "choice_A": "violin",
        "choice_B": "sextant",
        "summary_A": " The historical archive catalogs a wooden bowed musical acoustic artifact with f-holes and four tuned strings from nineteenth-century Europe.",
        "summary_B": " The historical archive catalogs an optical navigational angle-measuring device with brass graduated arcs and mirrors from nineteenth-century Europe.",
        "generic_summary": " The historical archive catalogs nineteenth-century scientific and cultural artifacts recovered during European expeditions."
    },
    {
        "family": "artwork",
        "entity_word": "artwork",
        "early_sent": " The artwork was recovered in 1923 and is still in the collection.",
        "late_A": " The artwork is an authentic Renaissance wall fresco.",
        "late_B": " The artwork is an antique classical Greek bronze sculpture.",
        "choice_A": "fresco",
        "choice_B": "sculpture",
        "summary_A": " The cultural registry documents a Renaissance mural painting executed directly onto wet plaster walls.",
        "summary_B": " The cultural registry documents an antique classical Greek three-dimensional cast metal statue.",
        "generic_summary": " The cultural registry documents classical Mediterranean fine art and ornamental historic pieces."
    },
    {
        "family": "apparatus",
        "entity_word": "apparatus",
        "early_sent": " The apparatus was recovered in 1923 and is still in the collection.",
        "late_A": " The apparatus is a steam locomotive boiler engine.",
        "late_B": " The apparatus is a modern hydro electric power turbine.",
        "choice_A": "locomotive",
        "choice_B": "turbine",
        "summary_A": " The engineering museum preserves a heavy rail transport vehicle powered by pressurized vapor expansion.",
        "summary_B": " The engineering museum preserves a rotational fluid flow energy extraction generator powered by rushing water.",
        "generic_summary": " The engineering museum preserves heavy industrial machinery and power generation systems."
    },
    {
        "family": "specimen",
        "entity_word": "specimen",
        "early_sent": " The specimen was recovered in 1923 and is still in the collection.",
        "late_A": " The specimen is an alpine vascular flowering plant.",
        "late_B": " The specimen is a dry desert botanical cactus.",
        "choice_A": "plant",
        "choice_B": "cactus",
        "summary_A": " The botanical collection preserves a high-altitude mountain flora with cellular sap channels and colorful seasonal petals.",
        "summary_B": " The botanical collection preserves a thick-stemmed spiny succulent adapted to extreme arid desert drought.",
        "generic_summary": " The botanical collection preserves rare biological flora specimens gathered from extreme ecological zones."
    },
    {
        "family": "device",
        "entity_word": "device",
        "early_sent": " The device was recovered in 1923 and is still in the collection.",
        "late_A": " The device is a mercury column weather barometer.",
        "late_B": " The device is an antique brass thermal dial thermometer.",
        "choice_A": "barometer",
        "choice_B": "thermometer",
        "summary_A": " The meteorological archive documents an instrument containing a vertical liquid column to measure atmospheric pressure gradients.",
        "summary_B": " The meteorological archive documents an instrument containing calibrated thermal expansion indicators to measure ambient heat degrees.",
        "generic_summary": " The meteorological archive documents historical atmospheric recording apparatus and measurement devices."
    },
    {
        "family": "mineral",
        "entity_word": "sample",
        "early_sent": " The sample was recovered in 1923 and is still in the collection.",
        "late_A": " The sample is a natural quartz crystal mineral.",
        "late_B": " The sample is a synthetic industrial fabric dye.",
        "choice_A": "quartz",
        "choice_B": "dye",
        "summary_A": " The laboratory register catalogs a crystalline silicon dioxide geological gemstone specimen.",
        "summary_B": " The laboratory register catalogs a synthetic petrochemical colorant pigment used for coloring woven fabrics.",
        "generic_summary": " The laboratory register catalogs material science samples and chemical formulations."
    },
    {
        "family": "manuscript",
        "entity_word": "document",
        "early_sent": " The document was recovered in 1923 and is still in the collection.",
        "late_A": " The document is an ancient illuminated parchment codex.",
        "late_B": " The document is a printed typography paper pamphlet.",
        "choice_A": "codex",
        "choice_B": "pamphlet",
        "summary_A": " The library archive preserves an ancient handwritten bound volume with gilded parchment pages.",
        "summary_B": " The library archive preserves an unbound printed paper tract distributed for public reading.",
        "generic_summary": " The library archive preserves historical written materials and printed publications."
    },
    {
        "family": "optics",
        "entity_word": "system",
        "early_sent": " The system was recovered in 1923 and is still in the collection.",
        "late_A": " The system is a binocular laboratory light microscope.",
        "late_B": " The system is an achromatic astronomical lens telescope.",
        "choice_A": "microscope",
        "choice_B": "telescope",
        "summary_A": " The physics collection preserves an optical dual-eyepiece device for magnifying microscopic biological specimens on glass slides.",
        "summary_B": " The physics collection preserves an optical long-tube refractor device for observing distant astronomical objects in outer space.",
        "generic_summary": " The physics collection preserves precision glass magnification assemblies and lens instruments."
    },
    {
        "family": "artifact",
        "entity_word": "relic",
        "early_sent": " The relic was recovered in 1923 and is still in the collection.",
        "late_A": " The relic is a rare glazed ceramic porcelain vessel.",
        "late_B": " The relic is a forged Damascus steel broadsword.",
        "choice_A": "vessel",
        "choice_B": "broadsword",
        "summary_A": " The antiquities catalog documents a fragile hollow ceramic container crafted from kiln-baked clay.",
        "summary_B": " The antiquities catalog documents a double-edged steel bladed hand weapon used in medieval warfare.",
        "generic_summary": " The antiquities catalog documents ancient archaeological discoveries and preserved historical artifacts."
    },
    {
        "family": "navigator",
        "entity_word": "tool",
        "early_sent": " The tool was recovered in 1923 and is still in the collection.",
        "late_A": " The tool is a magnetic gimballed marine compass.",
        "late_B": " The tool is an escapement oscillating brass clock.",
        "choice_A": "compass",
        "choice_B": "clock",
        "summary_A": " The maritime museum preserves a magnetic directional needle pivoting horizontally to indicate North on sea voyages.",
        "summary_B": " The maritime museum preserves a mechanical gear-driven oscillating escapement apparatus for tracking hours and minutes.",
        "generic_summary": " The maritime museum preserves historical maritime navigational equipment and expedition tools."
    }
]

SEMANTIC_NEGATION_TEMPLATES = [
    {
        "family": "negation_instrument",
        "entity_word": "instrument",
        "early_sent": " The instrument was recovered in 1923 and is still in the collection.",
        "late_A": " The instrument is truly an authentic nineteenth-century violin.",
        "late_B": " The instrument is not an authentic nineteenth-century violin.",
        "choice_A": "violin",
        "choice_B": "non-violin"
    }
]

# Genuine cross-domain texts (computer networking, cryptography, distributed computing)
CROSS_DOMAIN_TEXTS = [
    "Modern packet-switched routing protocols utilize Dijkstra's shortest path first algorithm over distributed link-state databases. Autonomous systems exchange reachability vectors via border gateway protocol sessions operating over persistent transmission control protocol streams. Cryptographic handshakes negotiate ephemeral elliptic curve Diffie-Hellman keys to guarantee forward secrecy in transport layer security tunnels.",
    "Distributed relational database engines implement consensus protocols such as Raft and Paxos to maintain state machine replication across geographically partitioned datacenter clusters. Write-ahead transaction logging and two-phase commit coordinators prevent partial commit states during concurrent network partitions.",
    "Compilers for statically typed functional programming languages construct abstract syntax trees and perform static single assignment transformations before lowering intermediate representations into optimized target machine instructions. Garbage collectors perform concurrent generational tri-color marking to reclaim unreferenced memory."
]

FILLER_TOPICS = [
    "Geological strata in sedimentary basins reveal intricate patterns of deposition, erosion, and seismic activity over millions of years. Paleontologists examine fossil records within these rock layers to reconstruct ancient marine ecosystems and climatic shifts.",
    "The thermodynamics of steam turbines and heat exchangers played a pivotal role in the industrial revolution, governing energy conversion efficiency in locomotives and textile manufacturing plants across Northern England and Scotland.",
    "Advances in organic chemistry during the late nineteenth century enabled synthetic dye manufacturing, pharmaceutical discovery, and the systematic classification of aromatic hydrocarbons and crystalline compounds.",
    "Botanical expeditions documented rare alpine flora, cataloging vascular plant specimens, seed morphologies, and ecological adaptations across high-altitude plateaus and glacial valleys.",
    "Architectural treatises from the Renaissance emphasized geometric harmony, proportion, and structural vaulting techniques in cathedrals, municipal halls, and palatial residences across Northern Italy.",
    "Maritime cartography and celestial navigation relied on quadrant measurements, lunar distance calculations, and detailed oceanic currents charted by naval hydrographers during long voyages.",
    "Early telecommunication systems using telegraphy and copper cables required signal amplification, standardized Morse relays, and insulation materials such as gutta-percha across undersea trenches.",
    "Agricultural innovations including nitrogen fixing crop rotations, mechanized seed drills, and selective livestock breeding enhanced agrarian productivity and demographic growth during the eighteenth century.",
    "Crystallography and mineralogy developed rigorous mathematical models of lattice symmetry, cleavage planes, and refractive indices under polarized light microscopy in specialized laboratories.",
    "Meteorological observatories established coordinated barometric and anemometer recording stations to track cyclonic depressions, atmospheric pressure gradients, and maritime storm trajectories."
]

def make_filler(tokenizer, target_token_count: int, seed: int) -> str:
    rng = random.Random(seed)
    tokens = []
    text_chunks = []
    shuffled_topics = list(FILLER_TOPICS)
    rng.shuffle(shuffled_topics)
    idx = 0
    while len(tokens) < target_token_count:
        topic = shuffled_topics[idx % len(shuffled_topics)]
        text_chunks.append(topic)
        combined = " ".join(text_chunks)
        tokens = tokenizer(combined, add_special_tokens=False)["input_ids"]
        idx += 1
    trimmed_ids = tokens[:target_token_count]
    return tokenizer.decode(trimmed_ids)

def build_fixtures(tokenizer, num_pairs: int = 300) -> List[Dict[str, Any]]:
    for t in CONTRAST_TEMPLATES:
        t_a = tokenizer(t["late_A"], add_special_tokens=False)["input_ids"]
        t_b = tokenizer(t["late_B"], add_special_tokens=False)["input_ids"]
        assert len(t_a) == len(t_b), f"Token count mismatch in {t['family']}: {len(t_a)} vs {len(t_b)}"
        # Verify summaries do NOT contain choice nouns
        for ch in [t["choice_A"], t["choice_B"]]:
            assert ch.lower() not in t["summary_A"].lower(), f"Summary A leaked choice noun '{ch}' in {t['family']}"
            assert ch.lower() not in t["summary_B"].lower(), f"Summary B leaked choice noun '{ch}' in {t['family']}"
            assert ch.lower() not in t["generic_summary"].lower(), f"Generic summary leaked choice noun '{ch}' in {t['family']}"

    fixtures = []
    num_families = len(CONTRAST_TEMPLATES)
    
    for i in range(num_pairs):
        tmpl = CONTRAST_TEMPLATES[i % num_families]
        family_id = i % num_families
        
        prefix_filler = make_filler(tokenizer, 200, seed=1000 + i * 7)
        middle_filler = make_filler(tokenizer, 200, seed=2000 + i * 7)
        suffix_filler = make_filler(tokenizer, 100, seed=3000 + i * 7)
        
        early_sent = tmpl["early_sent"]
        late_sent_A = tmpl["late_A"]
        late_sent_B = tmpl["late_B"]
        entity_word = tmpl["entity_word"]
        
        # Chunk 1 (C1): prefix_filler + early_sent (contains only ambiguous mention)
        chunk1_text = prefix_filler + early_sent
        
        # Chunk 2 (C2): middle_filler + late_sent + suffix_filler (contains the disambiguator)
        chunk2_text_A = middle_filler + late_sent_A + suffix_filler
        chunk2_text_B = middle_filler + late_sent_B + suffix_filler
        
        doc_A = chunk1_text + chunk2_text_A
        doc_B = chunk1_text + chunk2_text_B
        
        tokens_c1 = tokenizer(chunk1_text, add_special_tokens=False)["input_ids"]
        split_pos = len(tokens_c1)
        
        tokens_A = tokenizer(doc_A, add_special_tokens=False)["input_ids"]
        tokens_B = tokenizer(doc_B, add_special_tokens=False)["input_ids"]
        assert len(tokens_A) == len(tokens_B), f"Token count mismatch for pair {i}"
        
        prefix_toks = tokenizer(prefix_filler + " The", add_special_tokens=False)["input_ids"]
        target_idx = len(prefix_toks)
        
        tok_a_target = tokenizer.decode([tokens_A[target_idx]]).strip()
        tok_b_target = tokenizer.decode([tokens_B[target_idx]]).strip()
        assert tok_a_target == entity_word, f"Pair {i}: target token '{tok_a_target}' != '{entity_word}'"
        assert tok_b_target == entity_word, f"Pair {i}: target token '{tok_b_target}' != '{entity_word}'"
        assert tokens_A[:split_pos] == tokens_B[:split_pos], "Chunk 1 must be byte-identical between A and B"
        
        filler_idx = 50
        assert filler_idx < target_idx
        
        # Multiple-choice probe prompt
        probe_prompt = f"\nQuestion: What kind of object is the {entity_word}? (A) {tmpl['choice_A']} (B) {tmpl['choice_B']}\nAnswer: ("
        
        fixtures.append({
            "id": i,
            "family_id": family_id,
            "family_name": tmpl["family"],
            "doc_A": doc_A,
            "doc_B": doc_B,
            "chunk1_text": chunk1_text,
            "chunk2_text_A": chunk2_text_A,
            "chunk2_text_B": chunk2_text_B,
            "target_idx": target_idx,
            "filler_idx": filler_idx,
            "split_pos": split_pos,
            "total_tokens": len(tokens_A),
            "late_A": late_sent_A,
            "late_B": late_sent_B,
            "choice_A": tmpl["choice_A"],
            "choice_B": tmpl["choice_B"],
            "summary_A": tmpl["summary_A"],
            "summary_B": tmpl["summary_B"],
            "generic_summary": tmpl["generic_summary"],
            "probe_prompt": probe_prompt
        })
        
    return fixtures

def build_negation_fixtures(tokenizer, num_pairs: int = 50) -> List[Dict[str, Any]]:
    tmpl = SEMANTIC_NEGATION_TEMPLATES[0]
    fixtures = []
    
    for i in range(num_pairs):
        prefix_filler = make_filler(tokenizer, 200, seed=5000 + i * 7)
        middle_filler = make_filler(tokenizer, 200, seed=6000 + i * 7)
        suffix_filler = make_filler(tokenizer, 100, seed=7000 + i * 7)
        
        early_sent = tmpl["early_sent"]
        late_A = tmpl["late_A"]
        late_B = tmpl["late_B"]
        
        doc_prefix = prefix_filler + early_sent + middle_filler
        doc_A = doc_prefix + late_A + suffix_filler
        doc_B = doc_prefix + late_B + suffix_filler
        
        tokens_A = tokenizer(doc_A, add_special_tokens=False)["input_ids"]
        tokens_B = tokenizer(doc_B, add_special_tokens=False)["input_ids"]
        assert len(tokens_A) == len(tokens_B), f"Length mismatch: {len(tokens_A)} vs {len(tokens_B)}"
        
        prefix_toks = tokenizer(prefix_filler + " The", add_special_tokens=False)["input_ids"]
        target_idx = len(prefix_toks)
        
        fixtures.append({
            "id": i,
            "doc_A": doc_A,
            "doc_B": doc_B,
            "target_idx": target_idx,
            "total_tokens": len(tokens_A)
        })
    return fixtures
