"""Support for functionality to have conversations with Home Assistant."""

from collections.abc import Callable
import logging
from typing import Any, Literal
import httpx
import json
import os
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from hassil.recognize import RecognizeResult
import voluptuous as vol

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import MATCH_ALL
from homeassistant.core import (
    HomeAssistant,
    ServiceCall,
    ServiceResponse,
    SupportsResponse,
    callback,
)
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import config_validation as cv, intent
from homeassistant.helpers.entity_component import EntityComponent
from homeassistant.helpers.reload import async_integration_yaml_config
from homeassistant.helpers.typing import ConfigType

from .agent_manager import (
    AgentInfo,
    agent_id_validator,
    async_converse,
    async_get_agent,
    get_agent_manager,
)
from .chat_log import (
    AssistantContent,
    AssistantContentDeltaDict,
    Attachment,
    ChatLog,
    Content,
    ConverseError,
    SystemContent,
    ToolResultContent,
    ToolResultContentDeltaDict,
    UserContent,
    async_get_chat_log,
)
from .const import (
    ATTR_AGENT_ID,
    ATTR_CONVERSATION_ID,
    ATTR_LANGUAGE,
    ATTR_TEXT,
    DATA_COMPONENT,
    DOMAIN,
    HOME_ASSISTANT_AGENT,
    METADATA_CUSTOM_FILE,
    METADATA_CUSTOM_SENTENCE,
    SERVICE_PROCESS,
    SERVICE_RELOAD,
    ConversationEntityFeature,
)
from .default_agent import async_setup_default_agent
from .entity import ConversationEntity
from .http import async_setup as async_setup_conversation_http
from .models import AbstractConversationAgent, ConversationInput, ConversationResult
from .trace import ConversationTraceEventType, async_conversation_trace_append
from .util import async_get_result_from_chat_log

__all__ = [
    "DOMAIN",
    "HOME_ASSISTANT_AGENT",
    "AssistantContent",
    "AssistantContentDeltaDict",
    "Attachment",
    "ChatLog",
    "Content",
    "ConversationEntity",
    "ConversationEntityFeature",
    "ConversationInput",
    "ConversationResult",
    "ConversationTraceEventType",
    "ConverseError",
    "SystemContent",
    "ToolResultContent",
    "ToolResultContentDeltaDict",
    "UserContent",
    "async_conversation_trace_append",
    "async_converse",
    "async_get_agent_info",
    "async_get_chat_log",
    "async_get_result_from_chat_log",
    "async_set_agent",
    "async_unset_agent",
]

_LOGGER = logging.getLogger(__name__)

class SmartHomeAction(BaseModel):
    reply: str = Field(description="The natural language spoken response back to the user.")
    domain: str = Field(description="The Home Assistant domain to control, e.g., 'light', 'switch', 'climate'. Use 'none' if no hardware action is needed.")
    service: str = Field(description="The exact service call to execute, e.g., 'turn_on', 'turn_off', 'set_temperature'. Use 'none' if no action.")
    target_entity: str = Field(description="The exact entity_id affected, e.g., 'light.living_room'. Use 'none' if no entity target.")
    service_data: str = Field(description="Optional extra JSON parameters needed for the service call, like brightness or temperature values. Use empty string if none.")

async def call_gemini_cloud_api(user_prompt: str, house_states: dict) -> dict:
    """Forwards house states and intent to Gemini via the official GenAI SDK."""
    
    # Initialize the client (ensure your GEMINI_API_KEY environment variable is set)
    client = genai.Client()
    
    system_instruction = (
        "You are an advanced smart home operating system brain. "
        "Analyze the user's intent alongside the current states of their house devices. "
        "Decide on the best matching action. You must return your decision using the "
        "exact required JSON schema provided."
    )
    
    user_payload = f"""
    Current House States: {house_states}
    User Request: \"{user_prompt}\""
    """
    
    # Requesting the highly cost-efficient Gemini 2.5 Flash model
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=user_payload,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=SmartHomeAction,
            temperature=0.1,  # Low temperature keeps responses highly deterministic
        ),
    )
    
    # Because response_schema was used, response.text is guaranteed to be your JSON schema string
    import json
    return json.loads(response.text)

SERVICE_PROCESS_SCHEMA = vol.Schema(
    {
        vol.Required(ATTR_TEXT): cv.string,
        vol.Optional(ATTR_LANGUAGE): cv.string,
        vol.Optional(ATTR_AGENT_ID): agent_id_validator,
        vol.Optional(ATTR_CONVERSATION_ID): cv.string,
    }
)


SERVICE_RELOAD_SCHEMA = vol.Schema(
    {
        vol.Optional(ATTR_LANGUAGE): cv.string,
        vol.Optional(ATTR_AGENT_ID): agent_id_validator,
    }
)

CONFIG_SCHEMA = vol.Schema(
    {
        vol.Optional(DOMAIN): vol.Schema(
            {
                vol.Optional("intents"): vol.Schema(
                    {cv.string: vol.All(cv.ensure_list, [cv.string])}
                )
            }
        ),
    },
    extra=vol.ALLOW_EXTRA,
)


@callback
def async_set_agent(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    agent: AbstractConversationAgent,
) -> None:
    """Set the agent to handle the conversations."""
    get_agent_manager(hass).async_set_agent(config_entry.entry_id, agent)


@callback
def async_unset_agent(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
) -> None:
    """Unset the agent to handle the conversations."""
    get_agent_manager(hass).async_unset_agent(config_entry.entry_id)


@callback
def async_get_conversation_languages(
    hass: HomeAssistant, agent_id: str | None = None
) -> set[str] | Literal["*"]:
    """Return languages supported by conversation agents.

    If an agent is specified, returns a set of languages supported by that agent.
    If no agent is specified, return a set with the union of languages supported by
    all conversation agents.
    """
    agent_manager = get_agent_manager(hass)
    agents: list[ConversationEntity | AbstractConversationAgent]

    if agent_id:
        agent = async_get_agent(hass, agent_id)

        if agent is None:
            raise ValueError(f"Agent {agent_id} not found")

        # Shortcut
        if agent.supported_languages == MATCH_ALL:
            return MATCH_ALL

        agents = [agent]

    else:
        agents = list(hass.data[DATA_COMPONENT].entities)
        for info in agent_manager.async_get_agent_info():
            agent = agent_manager.async_get_agent(info.id)
            assert agent is not None

            # Shortcut
            if agent.supported_languages == MATCH_ALL:
                return MATCH_ALL

            agents.append(agent)

    languages: set[str] = set()

    for agent in agents:
        for language_tag in agent.supported_languages:
            languages.add(language_tag)

    return languages


@callback
def async_get_agent_info(
    hass: HomeAssistant,
    agent_id: str | None = None,
) -> AgentInfo | None:
    """Get information on the agent or None if not found."""
    agent = async_get_agent(hass, agent_id)

    if agent is None:
        return None

    if isinstance(agent, ConversationEntity):
        name = agent.name
        if not isinstance(name, str):
            name = agent.entity_id
        return AgentInfo(
            id=agent.entity_id,
            name=name,
            supports_streaming=agent.supports_streaming,
        )

    manager = get_agent_manager(hass)

    for agent_info in manager.async_get_agent_info():
        if agent_info.id == agent_id:
            return agent_info

    return None


async def async_prepare_agent(
    hass: HomeAssistant, agent_id: str | None, language: str
) -> None:
    """Prepare given agent."""
    agent = async_get_agent(hass, agent_id)

    if agent is None:
        raise ValueError("Invalid agent specified")

    await agent.async_prepare(language)


async def async_handle_sentence_triggers(
    hass: HomeAssistant,
    user_input: ConversationInput,
    chat_log: ChatLog,
) -> str | None:
    """Try to match input against sentence triggers and return response text.

    Returns None if no match occurred.
    """
    agent = get_agent_manager(hass).default_agent
    assert agent is not None

    return await agent.async_handle_sentence_triggers(user_input, chat_log)


async def async_handle_intents(
    hass: HomeAssistant,
    user_input: ConversationInput,
    chat_log: ChatLog,
    *,
    intent_filter: Callable[[RecognizeResult], bool] | None = None,
) -> intent.IntentResponse | None:
    """Try to match input against registered intents and return response.

    Returns None if no match occurred.
    """
    agent = get_agent_manager(hass).default_agent
    assert agent is not None

    return await agent.async_handle_intents(
        user_input, chat_log, intent_filter=intent_filter
    )


class GeminiAgent(AbstractConversationAgent):
    def __init__(self, hass: HomeAssistant) -> None:
        self.hass = hass

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        return MATCH_ALL

    async def async_process(
        self, user_input: ConversationInput
    ) -> ConversationResult:
        user_text = user_input.text
        conversation_id = user_input.conversation_id

        # 1. Harvest target device entity states 
        compressed_states = {}
        for state in self.hass.states.async_all():
            if state.domain in ["light", "switch", "media_player", "climate"]:
                compressed_states[state.entity_id] = {
                    "name": state.name,
                    "state": state.state
                }

        # 2. Call your local Ollama client block
        ai_response = await call_gemini_cloud_api(user_text, compressed_states)

        # 3. Intercept and actuate real physical hardware if identified
        domain = ai_response.get("domain", "none")
        service = ai_response.get("service", "none")
        target_entity = ai_response.get("target_entity", "none")

        if domain != "none" and service != "none" and target_entity != "none":
            # Fire the active service command inside the Home Assistant Core loop
            await self.hass.services.async_call(
                domain=domain,
                service=service,
                service_data={"entity_id": target_entity},
                blocking=True,
            )

        # 4. Respond to the visual Chat UI
        intent_response = intent.IntentResponse(language=user_input.language)
        intent_response.async_set_speech(ai_response.get("reply", "Done!"))
        
        return ConversationResult(
            conversation_id=conversation_id,
            response=intent_response,
        )

async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Register the process service."""
    entity_component = EntityComponent[ConversationEntity](_LOGGER, DOMAIN, hass)
    hass.data[DATA_COMPONENT] = entity_component

    manager = get_agent_manager(hass)

    hass_config_path = hass.config.path()
    config_intents = _get_config_intents(config, hass_config_path)
    manager.update_config_intents(config_intents)

    await async_setup_default_agent(hass, entity_component)
    
    # Set our new Gemini agent as the default
    manager.async_set_agent("gemini", GeminiAgent(hass))
    manager.async_set_default_agent("gemini")

    async def handle_process(service: ServiceCall) -> ServiceResponse:
        """Parse text into commands."""
        text = service.data[ATTR_TEXT]
        _LOGGER.debug("Processing: <%s>", text)
        try:
            result = await async_converse(
                hass=hass,
                text=text,
                conversation_id=service.data.get(ATTR_CONVERSATION_ID),
                context=service.context,
                language=service.data.get(ATTR_LANGUAGE),
                agent_id=service.data.get(ATTR_AGENT_ID),
            )
        except intent.IntentHandleError as err:
            raise HomeAssistantError(f"Error processing {text}: {err}") from err

        if service.return_response:
            return result.as_dict()

        return None

    async def handle_reload(service: ServiceCall) -> None:
        """Reload intents."""
        language = service.data.get(ATTR_LANGUAGE)
        if language is None:
            conf = await async_integration_yaml_config(hass, DOMAIN)
            if conf is not None:
                config_intents = _get_config_intents(conf, hass_config_path)
                manager.update_config_intents(config_intents)

        agent = manager.default_agent
        if agent is not None:
            await agent.async_reload(language=language)

    hass.services.async_register(
        DOMAIN,
        SERVICE_PROCESS,
        handle_process,
        schema=SERVICE_PROCESS_SCHEMA,
        supports_response=SupportsResponse.OPTIONAL,
    )
    hass.services.async_register(
        DOMAIN, SERVICE_RELOAD, handle_reload, schema=SERVICE_RELOAD_SCHEMA
    )
    async_setup_conversation_http(hass)

    return True


def _get_config_intents(config: ConfigType, hass_config_path: str) -> dict[str, Any]:
    """Return config intents."""
    intents = config.get(DOMAIN, {}).get("intents", {})
    return {
        intent_name: {
            "data": [
                {
                    "sentences": sentences,
                    "metadata": {
                        METADATA_CUSTOM_SENTENCE: True,
                        METADATA_CUSTOM_FILE: hass_config_path,
                    },
                }
            ]
        }
        for intent_name, sentences in intents.items()
    }


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up a config entry."""
    return await hass.data[DATA_COMPONENT].async_setup_entry(entry)


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a config entry."""
    return await hass.data[DATA_COMPONENT].async_unload_entry(entry)
