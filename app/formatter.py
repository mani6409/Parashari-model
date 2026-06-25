import logging
from typing import Any, Callable, Dict, List

from app.schemas import Document, FormatterError, ParsedRecord

logger = logging.getLogger("parasharai.formatter")

# Module-level registry for formatter functions
_FORMATTER_REGISTRY: Dict[str, Callable[[Any, ParsedRecord], Document]] = {}

def register_formatter(dataset_name: str):
    """Decorator to register a custom formatting function for a dataset name."""
    def decorator(func: Callable[[Any, ParsedRecord], Document]):
        _FORMATTER_REGISTRY[dataset_name] = func
        return func
    return decorator

class DocumentFormatter:
    """Registry-based document formatter to convert parsed JSON records into text documents."""

    def format(self, record: ParsedRecord) -> Document:
        """Dynamic dispatch to the formatting method based on the record's dataset name.
        
        Args:
            record (ParsedRecord): The normalized parsed record.
            
        Returns:
            Document: The formatted natural language Document ready for LLM consumption.
            
        Raises:
            FormatterError: If no formatter is registered or if formatting fails.
        """
        formatter_fn = _FORMATTER_REGISTRY.get(record.dataset_name)
        if not formatter_fn:
            msg = f"No formatter registered for dataset '{record.dataset_name}'"
            logger.error(msg)
            raise FormatterError(msg)

        try:
            doc = formatter_fn(self, record)
            logger.debug(f"Formatted record {record.record_number} of '{record.dataset_name}' -> Document ID '{doc.id}'")
            return doc
        except KeyError as key_err:
            msg = f"Missing required key {key_err} in record {record.record_number} of '{record.dataset_name}'"
            logger.error(msg)
            raise FormatterError(msg) from key_err
        except Exception as err:
            msg = f"Error formatting record {record.record_number} of '{record.dataset_name}': {err}"
            logger.error(msg)
            raise FormatterError(msg) from err

    # =====================================================================
    # Formatters for Individual Datasets
    # =====================================================================

    @register_formatter("courses")
    def _format_courses(self, record: ParsedRecord) -> Document:
        raw = record.raw_data
        slug = raw["slug"]
        name = raw["name"]
        subject_key = raw.get("subject_key", "general")
        tier = raw.get("tier", "unknown")
        order = raw.get("order", 0)
        is_active = raw.get("is_active", True)

        modules_lines: List[str] = []
        for m in raw.get("modules", []):
            module_no = m.get("module_no", "?")
            title = m.get("title", "Untitled")
            desc = m.get("description", "No description provided").strip()
            modules_lines.append(f"- Module {module_no}: {title}\n  Description: {desc}")

        modules_text = "\n".join(modules_lines) if modules_lines else "No modules defined."

        text = (
            f"Course Name: {name}\n"
            f"Slug: {slug}\n"
            f"Subject: {subject_key}\n"
            f"Tier: {tier}\n"
            f"Status: {'Active' if is_active else 'Inactive'}\n"
            f"Order/Sequence: {order}\n\n"
            f"Modules:\n{modules_text}"
        )

        metadata = {
            "slug": slug,
            "tier": tier,
            "subject": subject_key,
            "is_active": is_active,
            "source": record.source_filename,
            "document_type": "course"
        }

        return Document(
            id=f"course_{slug}",
            title=name,
            text=text,
            source=record.source_filename,
            document_type="course",
            metadata=metadata
        )

    @register_formatter("crash_courses")
    def _format_crash_courses(self, record: ParsedRecord) -> Document:
        raw = record.raw_data
        slug = raw["slug"]
        name = raw["name"]
        order = raw.get("order", 0)
        is_active = raw.get("is_active", True)

        modules_lines: List[str] = []
        for m in raw.get("modules", []):
            module_no = m.get("module_no", "?")
            title = m.get("title", "Untitled")
            desc = m.get("description", "No description provided").strip()
            modules_lines.append(f"- Module {module_no}: {title}\n  Description: {desc}")

        modules_text = "\n".join(modules_lines) if modules_lines else "No modules defined."

        text = (
            f"Crash Course Name: {name}\n"
            f"Slug: {slug}\n"
            f"Status: {'Active' if is_active else 'Inactive'}\n"
            f"Order/Sequence: {order}\n\n"
            f"Modules:\n{modules_text}"
        )

        metadata = {
            "slug": slug,
            "tier": "crash",
            "subject": None,
            "is_active": is_active,
            "source": record.source_filename,
            "document_type": "crash_course"
        }

        return Document(
            id=f"crash_{slug}",
            title=name,
            text=text,
            source=record.source_filename,
            document_type="crash_course",
            metadata=metadata
        )

    @register_formatter("mentors")
    def _format_mentors(self, record: ParsedRecord) -> Document:
        raw = record.raw_data
        name = raw["name"]
        s_no = raw.get("s_no", 0)
        subjects = raw.get("subjects", [])

        subjects_text = "\n".join(f"- {sub}" for sub in subjects) if subjects else "- None"

        text = (
            f"Mentor Name: {name}\n"
            f"Serial Number: {s_no}\n"
            f"Subjects / Specialties Taught:\n{subjects_text}"
        )

        metadata = {
            "name": name,
            "s_no": s_no,
            "subjects": subjects,
            "source": record.source_filename,
            "document_type": "mentor"
        }

        return Document(
            id=f"mentor_{s_no}_{name.lower().replace(' ', '_')}",
            title=f"Mentor Profile - {name}",
            text=text,
            source=record.source_filename,
            document_type="mentor",
            metadata=metadata
        )

    @register_formatter("faqs")
    def _format_faqs(self, record: ParsedRecord) -> Document:
        raw = record.raw_data
        faq_key = raw["faq_key"]
        category = raw.get("category", "general")
        question = raw["question"]
        answer_type = raw.get("answer_type", "static")
        answer = raw.get("answer", "").strip()
        note = raw.get("note", "").strip()
        related_data = raw.get("related_data")

        related_text = "None"
        if isinstance(related_data, dict):
            related_text = ", ".join(f"{k}: {v}" for k, v in related_data.items())

        text = (
            f"FAQ Question: {question}\n"
            f"FAQ Key: {faq_key}\n"
            f"Category: {category}\n"
            f"Answer Type: {answer_type}\n"
            f"Answer: {answer or 'N/A'}\n"
            f"Note/Resolution Strategy: {note or 'N/A'}\n"
            f"Related Data / Redirects: {related_text}"
        )

        metadata = {
            "faq_key": faq_key,
            "category": category,
            "answer_type": answer_type,
            "source": record.source_filename,
            "document_type": "faq"
        }

        return Document(
            id=f"faq_{faq_key}",
            title=f"FAQ - {question[:40]}...",
            text=text,
            source=record.source_filename,
            document_type="faq",
            metadata=metadata
        )

    @register_formatter("stairs")
    def _format_stairs(self, record: ParsedRecord) -> Document:
        raw = record.raw_data
        slug = raw["slug"]
        name = raw["name"]
        order = raw.get("order", 0)
        description = raw.get("description", "").strip()
        is_active = raw.get("is_active", True)

        text = (
            f"Stair/Level Name: {name}\n"
            f"Slug: {slug}\n"
            f"Order/Sequence: {order}\n"
            f"Status: {'Active' if is_active else 'Inactive'}\n"
            f"Description: {description}"
        )

        metadata = {
            "slug": slug,
            "order": order,
            "is_active": is_active,
            "source": record.source_filename,
            "document_type": "stair"
        }

        return Document(
            id=f"stair_{slug}",
            title=f"Spiritual Stair - {name}",
            text=text,
            source=record.source_filename,
            document_type="stair",
            metadata=metadata
        )

    @register_formatter("tier_defaults")
    def _format_tier_defaults(self, record: ParsedRecord) -> Document:
        raw = record.raw_data
        tier_key = raw["tier_key"]
        tier_name = raw["tier_name"]
        no_of_modules = raw.get("no_of_modules")
        learning_focus = raw.get("learning_focus", "").strip()
        is_certified = raw.get("is_certified", True)

        pricing = raw.get("pricing", {})
        curr_price = pricing.get("current_price", 0)
        orig_price = pricing.get("original_price", 0)
        currency = pricing.get("currency", "INR")

        duration = raw.get("duration", {})
        dur_display = duration.get("display_text", "N/A")
        live_weeks = duration.get("live_weeks", 0)
        rec_weeks = duration.get("recording_weeks", 0)
        tot_weeks = duration.get("total_weeks", 0)

        perks = raw.get("perks", [])
        perks_text = "\n".join(f"- {perk}" for perk in perks) if perks else "- None"

        text = (
            f"Tier Course Type: {tier_name}\n"
            f"Tier Key: {tier_key}\n"
            f"Number of Modules: {no_of_modules or 'Flexible'}\n"
            f"Certified: {'Yes' if is_certified else 'No'}\n"
            f"Learning Focus: {learning_focus}\n\n"
            f"Pricing Details:\n"
            f"- Current Price: {curr_price} {currency}\n"
            f"- Original Price: {orig_price} {currency}\n\n"
            f"Duration:\n"
            f"- Display: {dur_display}\n"
            f"- Live Weeks: {live_weeks}\n"
            f"- Recording Weeks: {rec_weeks}\n"
            f"- Total Weeks: {tot_weeks}\n\n"
            f"Additional Perks:\n{perks_text}"
        )

        metadata = {
            "tier_key": tier_key,
            "tier_name": tier_name,
            "is_certified": is_certified,
            "source": record.source_filename,
            "document_type": "tier_default"
        }

        return Document(
            id=f"tier_default_{tier_key}",
            title=f"Course Tier - {tier_name}",
            text=text,
            source=record.source_filename,
            document_type="tier_default",
            metadata=metadata
        )

    @register_formatter("discounts")
    def _format_discounts(self, record: ParsedRecord) -> Document:
        raw = record.raw_data
        discount_key = raw["discount_key"]
        title = raw["title"]
        rules = raw.get("rules", [])

        rules_lines: List[str] = []
        for r in rules:
            rule_no = r.get("rule_no", "?")
            desc = r.get("description", "").strip()
            example = r.get("example", "").strip()
            
            rule_details = [f"- Rule #{rule_no}: {desc}"]
            if example:
                rule_details.append(f"  Example/Usage: {example}")
                
            val_breakdown = []
            for k in ["total_free_value", "additional_value", "total_value", "offer_price"]:
                if k in r:
                    val_breakdown.append(f"{k.replace('_', ' ').title()}: {r[k]}")
            if val_breakdown:
                rule_details.append(f"  Value Breakdown: {', '.join(val_breakdown)}")
                
            rules_lines.append("\n".join(rule_details))

        rules_text = "\n\n".join(rules_lines) if rules_lines else "No rules defined."

        text = (
            f"Discount Program: {title}\n"
            f"Discount Key: {discount_key}\n\n"
            f"Rules and Policies:\n{rules_text}"
        )

        metadata = {
            "discount_key": discount_key,
            "title": title,
            "source": record.source_filename,
            "document_type": "discount"
        }

        return Document(
            id=f"discount_{discount_key}",
            title=title,
            text=text,
            source=record.source_filename,
            document_type="discount",
            metadata=metadata
        )

    @register_formatter("institute_info")
    def _format_institute_info(self, record: ParsedRecord) -> Document:
        raw = record.raw_data
        info_key = raw["info_key"]
        name = raw["name"]
        description = raw.get("description", "").strip()

        stats = raw.get("stats", {})
        students = stats.get("students_trained", 0)
        countries = stats.get("countries", 0)

        ai_platform = raw.get("ai_platform", {})
        platform_name = ai_platform.get("name", "N/A")
        platform_desc = ai_platform.get("description", "N/A").strip()

        placement = raw.get("placement", {})
        placement_guaranteed = placement.get("guaranteed", False)
        placement_desc = placement.get("description", "N/A").strip()
        placement_includes = ", ".join(placement.get("includes", []))

        facilities = "\n".join(f"- {fac}" for fac in raw.get("facilities_after_course", []))

        contact = raw.get("contact", {})
        address = contact.get("address", "N/A")
        email = contact.get("email", "N/A")
        phones = ", ".join(contact.get("phones", []))

        accreditations_list = []
        for acc in raw.get("accreditations", []):
            acc_name = acc.get("name", "N/A")
            acc_auth = acc.get("authority", "")
            acc_type = acc.get("type", "")
            acc_full = acc.get("full_form", "")
            
            parts = [acc_name]
            if acc_full:
                parts.append(f"({acc_full})")
            if acc_auth or acc_type:
                details = []
                if acc_auth:
                    details.append(f"Authority: {acc_auth}")
                if acc_type:
                    details.append(f"Type: {acc_type}")
                parts.append(f"[{', '.join(details)}]")
            accreditations_list.append("- " + " ".join(parts))

        accreditations_text = "\n".join(accreditations_list) if accreditations_list else "- None"

        text = (
            f"Institute Name: {name}\n"
            f"Key: {info_key}\n"
            f"Overview: {description}\n\n"
            f"Key Statistics:\n"
            f"- Students Trained: {students}+\n"
            f"- Countries Reached: {countries}\n\n"
            f"AI Learning Platform:\n"
            f"- Platform Name: {platform_name}\n"
            f"- Platform Description: {platform_desc}\n\n"
            f"Career Placement & Support:\n"
            f"- Guaranteed: {'Yes' if placement_guaranteed else 'No'}\n"
            f"- Details: {placement_desc}\n"
            f"- Support Included: {placement_includes}\n\n"
            f"Post-Course Facilities:\n{facilities}\n\n"
            f"Contact Information:\n"
            f"- Address: {address}\n"
            f"- Email: {email}\n"
            f"- Support Phones: {phones}\n\n"
            f"Accreditations and Recognition:\n{accreditations_text}"
        )

        metadata = {
            "info_key": info_key,
            "name": name,
            "source": record.source_filename,
            "document_type": "institute_info"
        }

        return Document(
            id=f"institute_info_{info_key}",
            title=name,
            text=text,
            source=record.source_filename,
            document_type="institute_info",
            metadata=metadata
        )
