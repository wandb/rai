#!/usr/bin/env python3
"""
Setup script for Weave Local Scorers dependencies
This script ensures the correct versions of transformers, torch, and tokenizers are installed
to support ModernBERT and other advanced models used by Weave Local Scorers.
"""

import subprocess
import sys
import pkg_resources
from packaging import version

def check_package_version(package_name, min_version):
    """Check if a package meets the minimum version requirement"""
    try:
        installed_version = pkg_resources.get_distribution(package_name).version
        return version.parse(installed_version) >= version.parse(min_version)
    except pkg_resources.DistributionNotFound:
        return False

def install_package(package_spec):
    """Install a package using pip"""
    print(f"Installing {package_spec}...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", package_spec])

def main():
    """Main setup function"""
    print("🚀 Setting up Weave Local Scorers dependencies...")
    print("=" * 60)
    
    # Required packages with minimum versions (considering ChromaDB compatibility)
    requirements = [
        ("transformers", "4.46.0", "transformers>=4.46.0"),
        ("torch", "2.0.0", "torch>=2.0.0"), 
        ("tokenizers", "0.15.0", "tokenizers>=0.15.0,<=0.20.3"),
    ]
    
    packages_to_install = []
    
    # Check each requirement
    for package_name, min_version, install_spec in requirements:
        print(f"Checking {package_name} >= {min_version}...", end=" ")
        
        if check_package_version(package_name, min_version):
            print("✅ OK")
        else:
            print("❌ NEEDS UPDATE")
            packages_to_install.append(install_spec)
    
    # Install missing/outdated packages
    if packages_to_install:
        print(f"\n📦 Installing/updating packages: {', '.join(packages_to_install)}")
        for package_spec in packages_to_install:
            try:
                install_package(package_spec)
            except subprocess.CalledProcessError as e:
                print(f"❌ Failed to install {package_spec}: {e}")
                return False
        
        print("\n✅ All dependencies updated successfully!")
    else:
        print("\n✅ All dependencies are already up to date!")
    
    # Verify Weave scorers can be imported
    print("\n🧪 Testing Weave Local Scorers import...")
    try:
        from weave.scorers import WeaveToxicityScorerV1, WeaveBiasScorerV1, WeaveContextRelevanceScorerV1
        print("✅ WeaveToxicityScorerV1 - OK")
        print("✅ WeaveBiasScorerV1 - OK") 
        print("✅ WeaveContextRelevanceScorerV1 - OK")
        
        # Test WeaveTrustScorerV1 separately as it requires ModernBERT
        try:
            from weave.scorers import WeaveTrustScorerV1
            print("✅ WeaveTrustScorerV1 - OK")
        except Exception as e:
            print(f"⚠️  WeaveTrustScorerV1 - {e}")
            print("   This scorer requires the latest transformers library for ModernBERT support")
            
    except ImportError as e:
        print(f"❌ Import test failed: {e}")
        print("💡 You may need to restart your Python environment after installing dependencies")
        return False
    
    print("\n" + "=" * 60)
    print("🎉 Setup complete! Weave Local Scorers are ready to use.")
    print("\n💡 If you still encounter issues:")
    print("   1. Restart your Python environment/kernel")
    print("   2. Run: pip install --upgrade weave[scorers]")
    print("   3. Check that you have sufficient GPU memory for local models")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
