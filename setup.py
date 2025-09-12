from setuptools import setup, find_packages

requirements = [
        # 'transformers==4.33.1',
        # 'transformers',
        'hazm',
        'pandas',
        'trl',
        'scikit-learn',
        # 'bitsandbytes',
        # 'peft',
        'evaluate',
        'prettytable'
]

setup(
    name='GlobalCoCoLA',
    version='2.0.0',
    author='Hojjat Mokhtarabadi',
    install_requires=requirements,
    packages=find_packages(include=['FarsInstruct'])
)
