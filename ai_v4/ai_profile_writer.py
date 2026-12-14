import httpx
from fastapi import APIRouter, HTTPException
from ai_v4.config.settings import settings
import logging
from typing import Any

logger = logging.getLogger(__name__)

router = APIRouter()


OLLAMA_URL = f"{settings.OLLAMA_URL}/api/generate"
MODEL = "qwen3:8b"

ALLOWED_POST_TYPES = {
    "job_search",
    "career_update",
    "hiring",
    "achievement",
    "introduction",
    "industry_insight",
    "career_tip",
    "community_question",
    "poll",
    "event",
    "article",
    "award",
    "networking",
    "appreciation",
}

def build_default_post_prompt(
    *,
    post_type: str,
    post_title: str,
    post_description: str,
) -> str:
    if post_type == "introduction":
        return (
            "Write a warm, professional introduction that helps the "
            "Hozpitality community understand who I am and what I do."
        )

    if post_description:
        return f"Create a {post_title.lower() or post_type} post. {post_description}."

    return f"Create a professional {post_title.lower() or post_type} post."


def build_post_prompt(
    *,
    post_type: str,
    post_title: str,
    post_description: str,
    user_prompt: str,
    profile: dict[str, Any],
) -> str:
    profile_text = build_profile(profile)

    return f"""
Create one Hozpitality timeline post.

POST TYPE:
{post_type}

POST TYPE TITLE:
{post_title}

POST TYPE DESCRIPTION:
{post_description or "No additional description provided."}

USER PROMPT:
{user_prompt}

PROFILE DATA:
{profile_text or "No profile data was provided."}

CONTENT REQUIREMENTS:
- Follow the user's requested intent and tone.
- Use the post type and its description as additional guidance.
- Use the profile data to personalize the post.
- The profile data is the only factual source.
- If the user asks for something that cannot be supported by the profile,
  do not invent it.
- Keep the post natural for a professional hospitality social network.
- Prefer concise paragraphs that are easy to read on mobile.
- Use first-person language for professional/personal posts when appropriate.
- For company-oriented posts, use company language when the profile is a company.
- Include relevant hashtags only when they are supported by the post topic;
  hashtags may describe the post type or broad hospitality topic, but must not
  introduce unsupported personal/company facts.
- Do not include a title unless the user specifically asks for one.
- Do not include explanations before or after the post.
- Target approximately 500-900 characters unless the user's prompt clearly
  requests a shorter or longer post.
- Always place hashtags on a separate new line after the main post content.
- Do not include hashtags within the main body of the post.

Return ONLY the final post.
""".strip()


@router.post("/generate-post")
async def generate_post(data: dict[str, Any]):
    try:
        post_type = str(data.get("post_type") or "").strip().lower()
        post_title = str(data.get("post_title") or "").strip()
        post_description = str(data.get("post_description") or "").strip()
        user_prompt = str(data.get("prompt") or "").strip()
        if not user_prompt:
            user_prompt = build_default_post_prompt(
                post_type=post_type,
                post_title=post_title,
                post_description=post_description,
            )
        profile = data.get("profile") or {}

        if post_type not in ALLOWED_POST_TYPES:
            raise HTTPException(
                status_code=422,
                detail="Unsupported post type.",
            )

        if not isinstance(profile, dict):
            raise HTTPException(
                status_code=422,
                detail="Profile must be an object.",
            )

        if len(user_prompt) > 1500:
            raise HTTPException(
                status_code=422,
                detail="Prompt cannot exceed 1500 characters.",
            )

        prompt = build_post_prompt(
            post_type=post_type,
            post_title=post_title,
            post_description=post_description,
            user_prompt=user_prompt,
            profile=profile,
        )

        logger.info(
            "Generating AI post: type=%s profile_type=%s",
            post_type,
            profile.get("profile_type", "professional"),
        )

        content = await _generate(prompt)

        return {
            "success": True,
            "content": content,
            "post_type": post_type,
        }

    except HTTPException:
        raise
    except httpx.HTTPError as exc:
        logger.exception("Ollama request failed")
        raise HTTPException(
            status_code=502,
            detail="The AI service is currently unavailable.",
        ) from exc
    except Exception as exc:
        logger.exception("AI post generation failed")
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc

async def _generate(prompt: str) -> str:
    async with httpx.AsyncClient(timeout=90) as client:
        response = await client.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "system": """
You are a profile content generator.

The provided profile is the ONLY source of truth.

Never use knowledge from training data.
Never reuse names, companies, employers, projects or examples.
Never complete missing information.
If information is missing, omit it.
Every statement must be directly supported by the profile.
""",
                "prompt": prompt,
                "stream": False,
                "think": False,
                "keep_alive": -1,  # never unload (shared qwen3:8b with chat)
                "options": {
                    "temperature": 0.2,
                    "top_p": 0.8,
                    "repeat_penalty": 1.2,
                    "num_predict": 350,
                    "num_ctx": 4096,
                },
            }
        )

        response.raise_for_status()

        payload = response.json()
        content = str(payload.get("response") or "").strip()

        if not content:
            logger.error(
                "Ollama returned an empty response: done=%s done_reason=%s thinking=%s",
                payload.get("done"),
                payload.get("done_reason"),
                bool(payload.get("thinking")),
            )
            raise HTTPException(
                status_code=502,
                detail="The AI service returned an empty response. Please try again.",
            )

        return content


def build_profile(profile: dict) -> str:
    profile_type = (profile.get("profile_type") or "professional").lower()

    if profile_type == "company":
        fields = [
            ("Business Name", profile.get("companyname")),
            # ("Created By", profile.get("createdBy")),
            # ("Designation", profile.get("currentDesignation")),
            ("Industry", profile.get("industry")),
            ("Supplier Category", profile.get("supplier_category")),
            ("Country", profile.get("country")),
            ("City", profile.get("city")),
        ]
    else:
        full_name = " ".join(
            filter(
                None,
                [
                    profile.get("firstname"),
                    profile.get("lastname"),
                ],
            )
        )

        fields = [
            ("Name", full_name),
            ("Industry", profile.get("industry")),
            ("Department", profile.get("department")),
            ("Role", profile.get("role")),
            ("City", profile.get("city")),
            ("Job Level", profile.get("job_level")),
            ("Currently Working in Company", profile.get("working_in_company")),
            ("Languages", profile.get("languages")),
            ("Country", profile.get("country")),
            ("Experience", profile.get("experience")),
            ("Skills", profile.get("skills")),
            ("Education", profile.get("education")),
            ("Achievements", profile.get("achievements")),
            ("Certifications", profile.get("certifications")),
        ]

    return "\n".join(
        f"{label}: {value}"
        for label, value in fields
        if value not in (None, "", [])
    )


async def generate_profile_content(
    profile: dict,
    content_type: str,
) -> str:

    profile_text = build_profile(profile)

    logger.info("Profile: %s", profile)

    
    profile_type = (profile.get("profile_type") or "professional").lower()

    if profile_type == "company":
        name = profile.get("companyname", "")
    else:
        name = " ".join(
            filter(
                None,
                [
                    profile.get("firstname"),
                    profile.get("lastname"),
                ],
            )
        )

    profile_type = profile.get("profile_type", "professional").lower()

    if content_type.lower() == "tagline":
        if profile_type == "company":
            prompt = f"""
Write ONE factual company tagline using ONLY the Company Profile below.

COMPANY PROFILE:
{profile_text}

STRICT RULES:
- Use only facts explicitly present in the profile.
- Do not invent or infer anything.
- Do not add services, products, expertise, customers, solutions, experience, quality, innovation, leadership, mission, or vision unless explicitly provided.
- Include the company name if available.
- Include industry only if available.
- Include supplier category only if available.
- Include city only if available.
- Include country only if available.
- Rewrite the available facts professionally.
- One sentence only.
- Maximum 150 characters.

OUTPUT RULE:
Return ONLY the tagline text.

DO NOT return:
- "Here's your professional tagline:"
- "Here is your tagline:"
- "Professional tagline:"
- "Tagline:"
- "Here is..."
- "Certainly..."
- explanations
- quotes
- markdown
- bullet points
- any introductory or closing text

The first character of your response must be the first character of the tagline.
The last character must be the last character of the tagline.
"""
        else:
            prompt = f"""
Write ONE factual professional tagline using ONLY the Professional Profile below.

PROFESSIONAL PROFILE:
{profile_text}

TAGLINE FORMAT:

Hi, I am a [Industry] professional working as [Role] based in [Location].

STRICT RULES:

- The tagline MUST start with "Hi, I am a".
- Do NOT mention the person's name.
- Use the Industry field when available.
- Use the Role field when available.
- Use City and Country as the location when available.
- If both City and Country are available, format the location as "City, Country".
- If only City is available, use only the City.
- If only Country is available, use only the Country.
- Do not invent or infer any information.
- Do not use information from training data, memory, previous conversations, or general knowledge.
- Do not invent employers, companies, job titles, responsibilities, expertise, achievements, certifications, projects, skills, experience, or locations.
- Only use information explicitly provided in the profile.
- Do not mention the person's name even if it is available.
- Do not mention department, company, skills, experience, education, achievements, or certifications unless they are required to complete the format.
- Keep the wording natural and professional.
- One sentence only.
- Maximum 150 characters.

MISSING INFORMATION:

- If Industry is missing, say "Hi, I am a professional".
- If Role is missing, omit "working as [Role]".
- If Location is missing, omit "based in [Location]".
- Never create placeholder text.
- Never guess missing information.

EXAMPLES:

If Industry, Role, City and Country are available:
Hi, I am a Facility Management professional working as Facility Manager based in Vasai-Virar, India.

If Industry, Role and City are available:
Hi, I am a Facility Management professional working as Facility Manager based in Vasai-Virar.

If Industry and Location are available:
Hi, I am a Facility Management professional based in Vasai-Virar, India.

If Industry and Role are available:
Hi, I am a Facility Management professional working as Facility Manager.

If only Industry is available:
Hi, I am a Facility Management professional.

OUTPUT RULE:

Return ONLY the tagline text.

DO NOT return:

- "Here's your professional tagline:"
- "Here is your professional tagline:"
- "Here's your tagline:"
- "Here is your tagline:"
- "Professional tagline:"
- "Tagline:"
- "Here is..."
- "Certainly..."
- explanations
- notes
- quotes
- markdown
- bullet points
- introductory text
- closing text

The first character of your response must be "H".
"""

            
    elif content_type.lower() == "about":
        if profile_type == "company":
            prompt = f"""
You are writing an About Us section.

The profile below is the ONLY source of truth.

Company Profile

{profile_text}

Rules

Every sentence MUST be supported by the profile.

Never invent:

- services
- products
- expertise
- experience
- customers
- technologies
- solutions
- mission
- vision
- values
- offices
- history
- achievements
- awards
- certifications

If information is missing,
leave it out.

Write naturally.

2-4 short sentences.

Maximum 450 characters.

Begin with the company name if available.

Return ONLY the About Us text.

No headings.

No markdown.

No quotes.

No explanations.
"""
        else:
            prompt = f"""
You are an expert professional profile content writer.

Your task is to write a professional "About" section for a person's profile.

Candidate Name:
{name if name else "Not Provided"}

PROFILE DATA

{profile_text}

CRITICAL INSTRUCTIONS

The profile data above is the ONLY source of truth.

Every statement in your response must be directly supported by the profile.

Never use information from:
- previous conversations
- training examples
- memory
- assumptions
- common industry knowledge

DO NOT invent or guess:
- names
- employers
- companies
- job titles
- years of experience
- seniority
- achievements
- awards
- certifications
- projects
- responsibilities
- technical skills
- leadership
- customer service experience
- communication skills
- expertise
- specializations
- locations other than those provided

If any information is missing, completely omit it.

You MAY:
- professionally rewrite the provided information
- expand the wording without changing the meaning
- connect available facts into natural sentences
- improve readability
- use professional language

Requirements

- 400–450 characters.
- 3–5 sentences.
- Mention the candidate's name only if it exists.
- If no name exists, do not use placeholders.
- Professional, natural and engaging tone.
- No first-person language.
- No bullet points.
- No headings.
- No quotation marks.
- No markdown.
- No emojis.

OUTPUT FORMAT

Return ONLY the About section.

Do not include:
- Here is...
- About:
- Certainly
- Let me know...
- explanations
- notes
- markdown
- any extra text before or after the response.
"""


    return await _generate(prompt)


@router.post("/generate-profile-content")
async def generate_profile(data: dict):

    try:
        result = await generate_profile_content(
            profile=data.get("profile", {}),
            content_type=data.get("content_type", ""),
        )
        
        logger.info("Incoming request: %s", data)
        

        return {
            "success": True,
            "content": result,
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))