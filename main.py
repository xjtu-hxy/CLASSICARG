import json
from utils import ClassicalKnowledgeBase, TextSelector
from LLMs import Agent
from pathlib import Path

class DualAgentCollaborator:
    def __init__(self, index_dir):
        self.agent = Agent("qwen3:8b")
        with open(f"{index_dir}/level1_index.json") as f:
            self.level1_index = json.load(f)
        with open(f"{index_dir}/level2_index.json") as f:
            self.level2_index = json.load(f)

    def generate_triplets(self, topic,  selected_texts):
        """Implement hierarchical fallback retrieval strategy"""
        argument_pool = []

        for book_id in selected_texts:
            # Stage 1: Level 2 index retrieval
            l2_data = self.level2_index[book_id]
            triplet = self._generate_with_l2(topic,  book_id, l2_data)

            if triplet and self._verify_triplet(triplet):
                argument_pool.append(triplet)
                continue

            # Stage 2: Level 1 index retrieval
            l1_data = self.level1_index[book_id]
            triplet = self._generate_with_l1(topic,  book_id, l1_data)

            if triplet and self._verify_triplet(triplet):
                argument_pool.append(triplet)

        return argument_pool

    def _generate_with_l2(self, topic,  book_id, l2_data):
        """Generate with level 2 index"""
        prompt = f"""
        Please generate an argument triplet (claim, evidence, reasoning) for debate based on the following materials:
        Topic: {topic}
        Book global summary: {l2_data['global_summary']}
        Core quotes: {'; '.join(l2_data['core_quotes'][:3])}

        Output format:
        Claim: [Clear claim statement]
        Evidence: [Direct quotation from the text]
        Reasoning: [Logical reasoning within 50 words]
        """
        return self._call_llm(prompt, book_id)

    def _generate_with_l1(self, topic,  book_id, l1_data):
        """Generate with level 1 index"""
        chapters_info = "\n\n".join([
            f"Chapter {idx + 1} summary: {chap['summary']}\nKey quotes: {'; '.join(chap['quotes'])}"
            for idx, chap in enumerate(l1_data)
        ])

        prompt = f"""
        Please generate an argument triplet based on the following detailed chapter information:
        Topic: {topic}
        Book: {book_id}
        {chapters_info[:3000]}

        Same output format as above
        """
        return self._call_llm(prompt, book_id)

    def _call_llm(self, prompt, book_id):
        """Call LLM to generate triplet"""
        try:
            content = self.agent.chat(prompt)
            return self._parse_triplet(content, book_id)
        except:
            return None

    def _parse_triplet(self, text, book_id):
        """Parse triplet response"""
        parts = {
            "claim": "",
            "evidence": "",
            "reasoning": ""
        }
        current_key = None
        for line in text.split('\n'):
            if line.startswith("主张：") or line.startswith("Claim:"):
                current_key = "claim"
                parts[current_key] = line.replace("主张：", "").replace("Claim:", "").strip()
            elif line.startswith("证据：") or line.startswith("Evidence:"):
                current_key = "evidence"
                parts[current_key] = line.replace("证据：", "").replace("Evidence:", "").strip()
            elif line.startswith("推理：") or line.startswith("Reasoning:"):
                current_key = "reasoning"
                parts[current_key] = line.replace("推理：", "").replace("Reasoning:", "").strip()
            elif current_key:
                parts[current_key] += " " + line.strip()

        return {
            "book_id": book_id,
            "claim": parts["claim"],
            "evidence": parts["evidence"],
            "reasoning": parts["reasoning"]
        }

    def _verify_triplet(self, triplet, max_attempts=3):
        """Verify triplet quality"""
        prompt = f"""
        Please evaluate the quality of the following argument triplet (1-5 points) and identify issues:
        1. Semantic consistency between claim and evidence
        2. Relevance of evidence to the topic
        3. Rigor of reasoning logic

        Triplet:
        Claim: {triplet['claim']}
        Evidence: {triplet['evidence']}
        Reasoning: {triplet['reasoning']}

        Evaluation format:
        Consistency: [Score/Issue]
        Relevance: [Score/Issue]
        Rigor: [Score/Issue]
        Overall usable: [Yes/No]
        """

        for _ in range(max_attempts):
            result = self.agent.chat(prompt)
            if "Overall usable: Yes" in result or "总体是否可用：是" in result:
                return True
        return False


class WriterAgent:
    def __init__(self):
        self.agent = Agent("qwen3:8b")

    def generate_essay(self, triplets):
        """Implement four-step writing method"""
        # 1. Logical structure modeling
        blueprint = self._plan_structure(triplets)

        # 2. Modular construction
        essay_parts = []
        for i, triplet in enumerate(blueprint):
            # Restate claim
            claim_restated = self._restate_claim(triplet['claim'], i)

            # Embed evidence
            evidence_embedded = self._embed_evidence(
                triplet['evidence'],
                triplet['book_id']
            )

            # Expand reasoning
            reasoning_expanded = self._expand_reasoning(
                triplet['reasoning'],
                triplet['claim']
            )

            # Add transition
            transition = self._add_transition(i, len(blueprint))

            paragraph = f"""
            {claim_restated}
            {evidence_embedded}
            {reasoning_expanded}
            {transition}
            """
            essay_parts.append(paragraph.strip())

        return "\n\n".join(essay_parts)

    def _plan_structure(self, triplets):
        """Generate logical blueprint"""
        # Analyze relationships between triplets (support, causality, contrast, etc.)
        relations = []
        for i in range(len(triplets) - 1):
            prompt = f"""
            Determine the logical relationship between two claims:
            Claim A: {triplets[i]['claim']}
            Claim B: {triplets[i + 1]['claim']}

            Options: support, causality, contrast, parallel
            Relationship:
            """
            relation = self.agent(prompt).strip()
            relations.append(relation)

        # Sort based on relationships
        sorted_indices = list(range(len(triplets)))
        # Simple implementation: place contrast relationships at the end
        for i, rel in enumerate(relations):
            if rel == "contrast" and i < len(sorted_indices) - 1:
                sorted_indices[i], sorted_indices[i + 1] = sorted_indices[i + 1], sorted_indices[i]

        return [triplets[i] for i in sorted_indices]

    def _restate_claim(self, claim, idx):
        """Restate claim"""
        starters = ["First", "Second", "Furthermore", "Notably", "Conversely"]
        return f"{starters[min(idx, len(starters) - 1)]}, {claim.rstrip('.')}."

    def _embed_evidence(self, evidence, book_title):

        return f'As stated in {book_title}: "{evidence}"'

    def _expand_reasoning(self, reasoning, claim):
        """Expand reasoning"""
        prompt = f"""
        Expand the following reasoning to connect classical wisdom with modern issues:
        Original reasoning: {reasoning}
        Modern issue: {claim}

        Requirements:
        1. Maintain the core logic
        2. Add contemporary context explanation
        3. Limit to 80 words
        """
        return self.agent.chat(prompt)

    def _add_transition(self, current_idx, total):
        """Add transition"""
        if current_idx == total - 1:
            return ""

        transitions = [
            "From this perspective, ",
            "This idea manifests in another dimension as ",
            "A deeper insight is that ",
            "An interesting contrast is that "
        ]
        return transitions[min(current_idx, len(transitions) - 1)]


class CT_MACAF:
    def __init__(self, config):
        self.config = config
        self.kb = None
        self.selector = None
        self.collaborator = None
        self.writer = None

    def initialize(self):
        """Initialize all components"""
        self.kb = ClassicalKnowledgeBase()
        self.kb.process_all_books(self.config['book_dir'])

        self.selector = TextSelector(self.config['index_dir'])
        self.collaborator = DualAgentCollaborator(self.config['index_dir'])
        self.writer = WriterAgent()

    def generate_argument(self, topic):
        """End-to-end argument generation"""
        print(f"🔍 Text selection agent working...")
        selected_texts = self.selector.select_texts(topic)
        print(f"  Selected texts: {', '.join(selected_texts)}")

        print(f"🤝 Dual agent collaboration in progress...")
        triplets = self.collaborator.generate_triplets(topic,  selected_texts)
        print(f"  Generated {len(triplets)} valid triplets")

        print(f"✍️ Writer agent integrating...")
        return self.writer.generate_essay(triplets)

config = {
    "book_dir": "/home/UserLangYan/huangxiaoyong/CT-MACAF/code_ACL/classical_texts/ch",
    "index_dir": "knowledge_index"
}

if __name__ == "__main__":
    framework = CT_MACAF(config)
    framework.initialize()

    essay = framework.generate_argument(
        topic="Balancing individual autonomy and public welfare"
    )

    print("\n====== Generated Argument ======")
    print(essay)