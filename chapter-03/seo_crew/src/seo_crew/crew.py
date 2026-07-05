from crewai import Agent, Crew, Process, Task, LLM
from crewai.knowledge.knowledge_config import KnowledgeConfig
from crewai.project import CrewBase, agent, crew, task
from crewai_tools import SerperDevTool, SerperScrapeWebsiteTool
from seo_crew.tools.image_generation_tool import ImageGenerationTool
from crewai.knowledge.source.text_file_knowledge_source import TextFileKnowledgeSource
from crewai.knowledge.source.json_knowledge_source import JSONKnowledgeSource

import os

llm_shared2 = LLM(
    #model="groq/openai/gpt-oss-120b", # works, tpm limit is annoying
    #model="openrouter/openai/gpt-oss-120b:free", # works, but slow
    model="openrouter/nvidia/nemotron-nano-9b-v2:free",
    #base_url="https://openrouter.ai/api/v1",
    #api_key=OPENROUTER_API_KEY,
    #max_tokens=1000,              # Lower this further to save room for the prompt
    timeout=120,
)

llm_shared = LLM(
    model='gemini/gemini-3.1-flash-lite',
    api_key=os.getenv("GEMINI_API_KEY"),
    #provider='google',
    temperature=1.0,
    timeout=120,
)

# Knowledge sources resolve relative to the working directory; CrewAI's
# knowledge loaders use the current working directory as the base, so
# these paths work when the project root (chapter-03/seo_crew/) is the
# CWD — which pyproject.toml's [project.scripts] entry guarantees via
# `uv run seo_crew`. If you run the module directly with a different
# CWD, use the absolute path form or the `knowledge/` prefix.
about_us_md = TextFileKnowledgeSource(file_paths=["about-us.md"])
competitors_json = JSONKnowledgeSource(file_paths=["competitors.json"])

knowledge_config = KnowledgeConfig(results_limit=30, score_threshold=0.4)

@CrewBase
class SeoCrew():
  agents_config = 'config/agents.yaml'
  tasks_config = 'config/tasks.yaml'

  @agent
  def keyword_researcher(self) -> Agent:
    return Agent(
      config=self.agents_config['keyword_researcher'],
      llm=llm_shared,
      max_rpm=10,             # Staggers requests to prevent 429s
      max_retry_limit=5,      # Forces agent to attempt self-healing on failure
      allow_delegation=False, # Stop agents from talking to each other (saves tokens)
      verbose=True,
      tools=[SerperDevTool()]
    )

  @agent
  def topic_researcher(self) -> Agent:
    return Agent(
      config=self.agents_config['topic_researcher'],
      llm=llm_shared,
      max_rpm=10,             # Staggers requests to prevent 429s
      max_retry_limit=5,      # Forces agent to attempt self-healing on failure
      allow_delegation=False, # Stop agents from talking to each other (saves tokens)
      verbose=True,
      tools=[SerperDevTool(), SerperScrapeWebsiteTool()]
    )

  @agent
  def blog_post_writer(self) -> Agent:
    return Agent(
      config=self.agents_config['blog_post_writer'],
      llm=llm_shared,
      max_rpm=10,             # Staggers requests to prevent 429s
      max_retry_limit=5,      # Forces agent to attempt self-healing on failure
      allow_delegation=False, # Stop agents from talking to each other (saves tokens)
      verbose=True,
      tools=[ImageGenerationTool(base_path="./artifacts/images")]
    )

  @task
  def keyword_research_task(self) -> Task:
    return Task(
      config=self.tasks_config['keyword_research_task'],
    )

  @task
  def topic_research_task(self) -> Task:
    return Task(
      config=self.tasks_config['topic_research_task'],
    )

  @task
  def blog_writing_task(self) -> Task:
    return Task(
      config=self.tasks_config['blog_writing_task'],
    )

  @crew
  def crew(self) -> Crew:
    return Crew(
      agents=self.agents,
      tasks=self.tasks,
      process=Process.sequential,
      verbose=True,
      knowledge_sources=[about_us_md, competitors_json],
      knowledge_config=knowledge_config,

      # for custom endpoint
      # embedder={
      #     "provider":"openai",
      #     "config": {
      #         #"model": "text-embedding-3-small",
      #         #"model": "nomic-ai/nomic-embed-text-v1.5",
      #         "model_name": "nomic-embed-text",
      #         "api_url": "http://localhost:31434/v1",
      #         #"model": "sentence-transformers/all-MiniLM-L6-v2",
      #         #"api_url": "https://api-inference.huggingface.co",
      #         #"base_url": os.environ["API_BASE"],
      #         #"api_key": os.environ["OPENAI_API_KEY"]
      #     }
      # }

      # for openrouter
      # embedder={
      #     "provider": "openai",
      #     "config": {
      #         "model": "openrouter/nomic-ai/nomic-embed-text-v1.5",
      #         "api_base": "https://openrouter.ai/api/v1",
      #         "api_key": os.environ.get("OPENROUTER_API_KEY")
      #     }
      # }
      # embedder={
      #   "provider": "huggingface",
      #   "config": {
      #       "model": "nomic-ai/nomic-embed-text-v1.5",
      #       "api_url": "https://huggingface.co"
      #   }
      # }

      # https://docs.crewai.com/v1.15.1/en/concepts/knowledge#embeddings-configuration
      # https://aistudio.google.com/app/rate-limit?timeRange=last-28-days
      embedder={
          "provider": "google-generativeai",
          "config": {
              #"model": "models/text-embedding-004",
              "model_name": 'gemini-embedding-001', # also works
              "api_key": os.getenv("GEMINI_API_KEY") # Explicitly pass it here too
          }
      }

    )
