from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field


class ClusterHierarchy(BaseModel):
    contact_reason: str = Field(description="Original title of the contact reason")
    contact_reason_group: str = Field(
        description="Name designating the group of contact reasons that this belongs to."
    )


cluster_hierarchy_parser = JsonOutputParser(pydantic_object=ClusterHierarchy)


PROMPT_HIERARCHY_TASK = PromptTemplate.from_template(
    """You will be given a list of reasons that customers have contacted an E-commerce platform.
I want you to group these reasons into similar groups.
You should give an apropriate name to the group that you have created.
Your input will be in the form: contact_reason_1<new_line>contact_reason_2<new_line>... etc.
Output in json, one entry for each of the contact reasons in the list.
E.g. if you think contact_reason_1 belongs to group X and contact_reason_2 belongs to group Y then you should output only
("contact_reason_1": "group X", "contact_reason_2": "group Y", ... )
where "(" and ")" should be replaced with curly brackets.

Here is the list of contact reasons:
{contact_reasons}""",
    partial_variables={
        "format_instructions": cluster_hierarchy_parser.get_format_instructions()
    },
)

class LabellingResult(BaseModel):
    label: str
    
transcript_label_parser = JsonOutputParser(pydantic_object=LabellingResult)

LABELLING_PROMPT_V2 = PromptTemplate.from_template(
    """You will be shown a summary of a customer service interaction from an E-commerce platform. The summary describes the customer's response to a survey. Customers are referred to as Members. Your task is to label this interaction using one of the labels provided.
    
    You should use the label only to make a decision on the most appropriate label for the interaction. If multiple contact reasons are described then you should focus on the first one described. Return your choice of label in the valid json with one key "label" and nothing else. If you are unable to make an appropriate choice of label from the list then you should return the label "Other".

    Here is the  summary of the interaction:
    {contact_reason}

    Here are the label choices:
    {label_choices}
    """,
    partial_variables={
        "format_instructions": transcript_label_parser.get_format_instructions()
    },
)