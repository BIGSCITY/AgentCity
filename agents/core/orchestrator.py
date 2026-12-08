from __future__ import annotations

import asyncio
from typing import Callable, Dict, Iterable, List

from agents.literature.workflow import get_literature_workflow
from agents.modern_runtime import LEGACY_RUNTIME_MESSAGE

from .config import AppPaths, build_default_context, resolve_year_filter
from .pipeline import AgentPipeline
from .storage import StageStorage
from .types import WorkflowDefinition


WorkflowFactory = Callable[[], WorkflowDefinition]

class AgentOrchestrator:
    """Coordinates workflow execution for CLI runs and the API server."""

    def __init__(self, *, paths: AppPaths, logger, stage_callback=None) -> None:
        from claude_agent_sdk import ClaudeAgentOptions

        self.paths = paths
        self.logger = logger
        self._stage_callback = stage_callback
        self._lock = asyncio.Lock()
        self._workflow_registry: Dict[str, WorkflowFactory] = {
            "literature": get_literature_workflow,
        }
        self._options = ClaudeAgentOptions(
            tools=[], permission_mode="dontAsk", setting_sources=[], strict_mcp_config=True,
        )

    async def run_workflows(
        self,
        workflow_names: Iterable[str],
        *,
        search_terms: List[str] | None = None,
        selected_papers: List[dict] | None = None,
        year_filter: str | None = None,
        conference_filters: List[str] | None = None,
        preserve_stage_log: bool = False,
        stage_notes: Dict[str, str] | None = None,
    ) -> None:
        from claude_agent_sdk import ClaudeSDKClient

        workflows = self._materialize_workflows(workflow_names)
        if not workflows:
            raise ValueError("No workflows resolved for execution.")

        async with self._lock:
            context = build_default_context(self.paths)
            context.search_terms = list(search_terms or [])
            context.selected_papers = list(selected_papers or [])

            normalized_year, year_label, year_value, year_start, year_end = resolve_year_filter(year_filter)

            context.search_year_mode = normalized_year
            context.search_year_label = year_label
            context.search_year_value = year_value
            context.search_year_start = year_start
            context.search_year_end = year_end
            conference_list = [
                entry.strip()
                for entry in (conference_filters or [])
                if isinstance(entry, str) and entry.strip()
            ]
            if conference_list:
                context.conferences = conference_list
                context.search_conference_filters = conference_list
            else:
                context.search_conference_filters = []
            if stage_notes:
                context.stage_notes.update(stage_notes)

            storage = StageStorage(self.paths.stage_log)
            if not preserve_stage_log:
                storage.reset()

            async with ClaudeSDKClient(options=self._options) as client:
                pipeline = AgentPipeline(
                    client=client,
                    workflows=workflows,
                    storage=storage,
                    logger=self.logger,
                    context=context,
                    stage_callback=self._stage_callback,
                )
                await pipeline.run()

    async def run_full_pipeline(self) -> None:
        raise RuntimeError(LEGACY_RUNTIME_MESSAGE)

    async def run_literature(
        self,
        search_terms: List[str],
        *,
        year_filter: str | None = None,
        conference_filters: List[str] | None = None,
    ) -> None:
        await self.run_workflows(
            ["literature"],
            search_terms=search_terms,
            year_filter=year_filter,
            conference_filters=conference_filters,
        )

    async def run_migration(self, selected_papers: List[dict]) -> None:
        await self.run_migration_sequence(selected_papers)

    async def run_migration_sequence(self, selected_papers: List[dict]) -> None:
        if selected_papers:
            raise RuntimeError(LEGACY_RUNTIME_MESSAGE)

    async def run_tuning(self, selected_papers: List[dict]) -> None:
        await self.run_tuning_sequence(selected_papers)

    async def run_tuning_sequence(self, selected_papers: List[dict]) -> None:
        if selected_papers:
            raise RuntimeError(LEGACY_RUNTIME_MESSAGE)

    def _materialize_workflows(self, names: Iterable[str]) -> List[WorkflowDefinition]:
        workflows = []
        for name in names:
            if name in {"migration", "tuning"}:
                raise RuntimeError(LEGACY_RUNTIME_MESSAGE)
            factory = self._workflow_registry.get(name)
            if not factory:
                raise ValueError(f"Unknown workflow requested: {name}")
            workflows.append(factory())
        return workflows


__all__ = ["AgentOrchestrator"]
