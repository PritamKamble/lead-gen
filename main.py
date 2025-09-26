from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import os
import asyncio
import aiohttp
from typing import List, Optional, Dict, Any
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from tavily import TavilyClient
from bs4 import BeautifulSoup
import re
import json
from urllib.parse import urljoin, urlparse
from fake_useragent import UserAgent

# Load environment variables
load_dotenv()

# Configure LangSmith tracing if enabled
if os.getenv("LANGSMITH_TRACING", "false").lower() == "true":
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_ENDPOINT"] = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGSMITH_API_KEY", "")
    os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "default")
    print("✓ LangSmith tracing enabled")
else:
    print("LangSmith tracing disabled")

app = FastAPI(title="FastAPI with LangChain", description="A FastAPI application integrated with LangChain and OpenAI")

# Initialize LangChain OpenAI
try:
    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0.7
    )
except Exception as e:
    print(f"Error initializing OpenAI: {e}")
    llm = None

# Initialize Tavily client
try:
    tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY")) if os.getenv("TAVILY_API_KEY") else None
    if tavily_client:
        print("✓ Tavily search client initialized")
except Exception as e:
    print(f"Error initializing Tavily: {e}")
    tavily_client = None

# Mount static files directory (optional, for serving CSS, JS, images, etc.)
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

# Pydantic models for request/response
class ChatRequest(BaseModel):
    message: str
    system_prompt: str = "You are a helpful assistant."

class ChatResponse(BaseModel):
    response: str

class SearchRequest(BaseModel):
    query: str
    max_results: int = 5

class SearchResponse(BaseModel):
    query: str
    results: list

# Lead Generation Models
class CompanySearchRequest(BaseModel):
    industry: str = Field(..., description="Industry to search for (e.g., 'software', 'healthcare', 'fintech')")
    location: Optional[str] = Field(None, description="Location filter (e.g., 'San Francisco', 'New York')")
    company_size: Optional[str] = Field(None, description="Company size (e.g., 'startup', 'small', 'medium', 'large')")
    keywords: Optional[List[str]] = Field(None, description="Additional keywords to search for")
    max_results: int = Field(5, description="Maximum number of companies to find", ge=1, le=20)

class CompanyInsight(BaseModel):
    company_name: str
    website_url: str
    industry: str
    description: str
    key_services: List[str]
    recent_news: List[str]
    contact_info: Dict[str, Any]
    social_media: Dict[str, str]
    company_size_estimate: str
    technologies_used: List[str]

class LeadGenerationResponse(BaseModel):
    search_criteria: CompanySearchRequest
    companies_found: List[CompanyInsight]
    total_results: int

class OutreachRequest(BaseModel):
    company_insight: CompanyInsight
    sender_name: str = Field(..., description="Name of the person sending the outreach")
    sender_company: str = Field(..., description="Company the sender represents")
    sender_role: str = Field(..., description="Role/title of the sender")
    service_offering: str = Field(..., description="What service/product you're offering")
    message_tone: str = Field("professional", description="Tone: professional, friendly, casual")
    message_length: str = Field("medium", description="Length: short, medium, long")

class OutreachResponse(BaseModel):
    personalized_message: str
    subject_line: str
    key_personalization_points: List[str]

@app.get("/")
async def root():
    """
    Root endpoint that serves the index.html file
    """
    return FileResponse("index.html")

@app.get("/health")
async def health_check():
    """
    Health check endpoint to verify LangChain, OpenAI, and Tavily setup
    """
    openai_configured = llm is not None
    langsmith_enabled = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    tavily_configured = tavily_client is not None
    
    return {
        "status": "healthy",
        "openai_configured": openai_configured,
        "openai_model": os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"),
        "langsmith_tracing": langsmith_enabled,
        "langsmith_project": os.getenv("LANGSMITH_PROJECT") if langsmith_enabled else None,
        "tavily_search": tavily_configured
    }

@app.post("/chat", response_model=ChatResponse)
async def chat_with_ai(request: ChatRequest):
    """
    Chat endpoint using LangChain and OpenAI
    """
    if llm is None:
        raise HTTPException(status_code=500, detail="OpenAI is not properly configured")
    
    try:
        messages = [
            SystemMessage(content=request.system_prompt),
            HumanMessage(content=request.message)
        ]
        
        response = llm.invoke(messages)
        
        return ChatResponse(response=response.content)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing chat request: {str(e)}")

@app.post("/search", response_model=SearchResponse)
async def web_search(request: SearchRequest):
    """
    Web search endpoint using Tavily
    """
    if tavily_client is None:
        raise HTTPException(status_code=500, detail="Tavily search is not properly configured")
    
    try:
        # Perform search using Tavily
        search_result = tavily_client.search(
            query=request.query,
            max_results=request.max_results
        )
        
        # Extract results
        results = search_result.get("results", [])
        
        return SearchResponse(query=request.query, results=results)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing search request: {str(e)}")

# Lead Generation Helper Functions
async def scrape_website(url: str) -> Dict[str, Any]:
    """Scrape a company website for insights"""
    try:
        ua = UserAgent()
        headers = {
            'User-Agent': ua.random,
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
        }
        
        timeout = aiohttp.ClientTimeout(total=10)
        async with aiohttp.ClientSession(timeout=timeout, headers=headers) as session:
            async with session.get(url) as response:
                if response.status == 200:
                    html = await response.text()
                    soup = BeautifulSoup(html, 'lxml')
                    
                    # Extract company information
                    insights = {
                        'title': soup.find('title').get_text() if soup.find('title') else '',
                        'description': '',
                        'services': [],
                        'technologies': [],
                        'contact_info': {},
                        'social_media': {}
                    }
                    
                    # Extract meta description
                    meta_desc = soup.find('meta', attrs={'name': 'description'})
                    if meta_desc:
                        insights['description'] = meta_desc.get('content', '')
                    
                    # Extract services/products from common sections
                    service_keywords = ['service', 'product', 'solution', 'offering']
                    for keyword in service_keywords:
                        elements = soup.find_all(['h1', 'h2', 'h3', 'h4'], string=re.compile(keyword, re.I))
                        for element in elements:
                            if element.parent:
                                text = element.parent.get_text().strip()
                                if len(text) < 200:
                                    insights['services'].append(text)
                    
                    # Extract technology stack from common indicators
                    tech_indicators = soup.find_all(['script', 'link'])
                    technologies = set()
                    for element in tech_indicators:
                        src = element.get('src', '') + element.get('href', '')
                        if 'react' in src.lower():
                            technologies.add('React')
                        if 'angular' in src.lower():
                            technologies.add('Angular')
                        if 'vue' in src.lower():
                            technologies.add('Vue.js')
                        if 'bootstrap' in src.lower():
                            technologies.add('Bootstrap')
                        if 'jquery' in src.lower():
                            technologies.add('jQuery')
                    
                    insights['technologies'] = list(technologies)[:5]  # Limit to 5
                    
                    # Extract contact information
                    email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
                    phone_pattern = re.compile(r'(\+?1[-.\s]?)?\(?([0-9]{3})\)?[-.\s]?([0-9]{3})[-.\s]?([0-9]{4})')
                    
                    text_content = soup.get_text()
                    emails = email_pattern.findall(text_content)
                    phones = phone_pattern.findall(text_content)
                    
                    if emails:
                        insights['contact_info']['email'] = emails[0]
                    if phones:
                        insights['contact_info']['phone'] = ''.join(phones[0])
                    
                    # Extract social media links
                    social_links = soup.find_all('a', href=True)
                    for link in social_links:
                        href = link['href']
                        if 'linkedin.com' in href:
                            insights['social_media']['linkedin'] = href
                        elif 'twitter.com' in href or 'x.com' in href:
                            insights['social_media']['twitter'] = href
                        elif 'facebook.com' in href:
                            insights['social_media']['facebook'] = href
                    
                    return insights
                else:
                    return {'error': f'HTTP {response.status}'}
    
    except Exception as e:
        return {'error': str(e)}

async def search_companies(criteria: CompanySearchRequest) -> List[Dict[str, Any]]:
    """Search for companies using Tavily"""
    if not tavily_client:
        raise HTTPException(status_code=500, detail="Tavily search is not configured")
    
    # Build search query
    query_parts = [criteria.industry, "companies"]
    
    if criteria.location:
        query_parts.append(criteria.location)
    
    if criteria.company_size:
        if criteria.company_size.lower() == 'startup':
            query_parts.append("startup")
        elif criteria.company_size.lower() == 'small':
            query_parts.append("small business")
        elif criteria.company_size.lower() == 'large':
            query_parts.append("enterprise")
    
    if criteria.keywords:
        query_parts.extend(criteria.keywords)
    
    search_query = " ".join(query_parts)
    
    try:
        # Search for companies
        search_result = tavily_client.search(
            query=search_query,
            max_results=criteria.max_results * 2  # Get more results to filter
        )
        
        companies = []
        seen_domains = set()
        
        for result in search_result.get("results", []):
            url = result.get("url", "")
            title = result.get("title", "")
            content = result.get("content", "")
            
            # Extract domain to avoid duplicates
            domain = urlparse(url).netloc.lower()
            if domain in seen_domains:
                continue
            seen_domains.add(domain)
            
            # Filter out non-company results
            if any(keyword in url.lower() for keyword in ['wikipedia', 'linkedin.com/in/', 'crunchbase']):
                continue
            
            companies.append({
                'name': title.split('|')[0].strip() if '|' in title else title,
                'url': url,
                'description': content,
                'domain': domain
            })
            
            if len(companies) >= criteria.max_results:
                break
        
        return companies
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error searching for companies: {str(e)}")

async def generate_company_insights(companies: List[Dict[str, Any]]) -> List[CompanyInsight]:
    """Generate detailed insights for each company"""
    insights = []
    
    for company_data in companies:
        try:
            # Scrape website for additional insights
            website_data = await scrape_website(company_data['url'])
            
            # Search for recent news about the company
            news_query = f"{company_data['name']} news recent"
            try:
                news_results = tavily_client.search(query=news_query, max_results=3)
                recent_news = [result.get('title', '') for result in news_results.get('results', [])]
            except:
                recent_news = []
            
            # Estimate company size based on website complexity and content
            company_size = "Unknown"
            if website_data.get('technologies'):
                tech_count = len(website_data['technologies'])
                if tech_count > 3:
                    company_size = "Medium-Large"
                elif tech_count > 1:
                    company_size = "Small-Medium"
                else:
                    company_size = "Small"
            
            insight = CompanyInsight(
                company_name=company_data['name'],
                website_url=company_data['url'],
                industry=company_data.get('industry', 'Unknown'),
                description=website_data.get('description') or company_data['description'],
                key_services=website_data.get('services', [])[:5],
                recent_news=recent_news,
                contact_info=website_data.get('contact_info', {}),
                social_media=website_data.get('social_media', {}),
                company_size_estimate=company_size,
                technologies_used=website_data.get('technologies', [])
            )
            
            insights.append(insight)
            
        except Exception as e:
            print(f"Error processing company {company_data['name']}: {e}")
            continue
    
    return insights

@app.post("/generate-leads", response_model=LeadGenerationResponse)
async def generate_leads(request: CompanySearchRequest):
    """Generate leads based on company search criteria"""
    try:
        # Search for companies
        companies = await search_companies(request)
        
        if not companies:
            return LeadGenerationResponse(
                search_criteria=request,
                companies_found=[],
                total_results=0
            )
        
        # Generate insights for each company
        company_insights = await generate_company_insights(companies)
        
        return LeadGenerationResponse(
            search_criteria=request,
            companies_found=company_insights,
            total_results=len(company_insights)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating leads: {str(e)}")

@app.post("/generate-outreach", response_model=OutreachResponse)
async def generate_outreach_message(request: OutreachRequest):
    """Generate personalized outreach message"""
    if llm is None:
        raise HTTPException(status_code=500, detail="OpenAI is not properly configured")
    
    try:
        company = request.company_insight
        
        # Prepare context for AI
        context = f"""
        Company: {company.company_name}
        Website: {company.website_url}
        Industry: {company.industry}
        Description: {company.description}
        Services: {', '.join(company.key_services)}
        Technologies: {', '.join(company.technologies_used)}
        Recent News: {'; '.join(company.recent_news)}
        Company Size: {company.company_size_estimate}
        """
        
        # Create personalized outreach prompt
        system_prompt = f"""You are an expert at writing personalized outreach messages for B2B sales. 
        Generate a personalized outreach message with the following requirements:
        - Sender: {request.sender_name} from {request.sender_company} ({request.sender_role})
        - Service offering: {request.service_offering}
        - Tone: {request.message_tone}
        - Length: {request.message_length}
        - Include specific references to the company's business, recent news, or technologies
        - Make it compelling and not salesy
        - Focus on value proposition
        
        Also provide:
        1. A compelling subject line
        2. Key personalization points you used
        """
        
        user_message = f"""
        Write a personalized outreach message for this company:
        {context}
        
        Make sure to reference specific details about their business, technology stack, or recent developments to show you've done your research.
        """
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message)
        ]
        
        response = llm.invoke(messages)
        ai_response = response.content
        
        # Parse the AI response (basic parsing)
        lines = ai_response.split('\n')
        subject_line = ""
        message = ""
        personalization_points = []
        
        current_section = "message"
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            if "subject" in line.lower() and ":" in line:
                subject_line = line.split(":", 1)[1].strip()
                current_section = "subject"
            elif "personalization" in line.lower() and ":" in line:
                current_section = "personalization"
            elif current_section == "personalization" and (line.startswith("-") or line.startswith("•")):
                personalization_points.append(line[1:].strip())
            elif current_section == "message" and not any(keyword in line.lower() for keyword in ["subject", "personalization"]):
                message += line + "\n"
        
        # Clean up the message
        message = message.strip()
        if not subject_line:
            subject_line = f"Partnership Opportunity - {request.sender_company} & {company.company_name}"
        
        if not personalization_points:
            personalization_points = [
                f"Referenced their {company.industry} industry focus",
                f"Mentioned their use of {', '.join(company.technologies_used[:2])}",
                f"Acknowledged their recent developments"
            ]
        
        return OutreachResponse(
            personalized_message=message,
            subject_line=subject_line,
            key_personalization_points=personalization_points
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating outreach message: {str(e)}")

# Running the application:
# Use FastAPI development server:
# fastapi dev main.py

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)